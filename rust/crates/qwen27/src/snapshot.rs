//! The 27B's prompt states for the cache: DeltaNet states, attention K/V
//! rows and the drafter's taps.
//!
//! Port of `zig/src/families/qwen27/snapshot.zig` (90 lines) — the private
//! state's one-pass blit save/restore. macOS-gated. The drafter rides the
//! port's raw-pointer bridge (upstream `?*Draft`).

#![cfg(target_os = "macos")]

use tensorfold_metal::sync::{CommandBuffer, OwnedBlit};
use tensorfold_metal::{Buffer, MTLResourceOptions};

use crate::decode_round::Runner;
use crate::dflash::runtime_model::Model as Draft;

/// Why a snapshot refused (upstream snapshot.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    SnapshotAlignment,
    SnapshotSize,
    SnapshotGpuFailure,
    SnapshotLayout,
    NotAtMark,
    BadDraftContext,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::SnapshotAlignment => "a snapshot part is not 4-byte aligned",
            Error::SnapshotSize => "the parts' total does not match the state",
            Error::SnapshotGpuFailure => "the snapshot's command buffer failed",
            Error::SnapshotLayout => "the state does not fit the runner",
            Error::NotAtMark => "the runner is not at the snapshot's mark",
            Error::BadDraftContext => "the drafter is not at the snapshot's mark",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModePrivate | MTLResourceOptions::HazardTrackingModeUntracked
}

/// One kept state: its bytes in a GPU buffer, its position and the
/// drafter's committed end there (upstream snapshot.zig:7  State).
pub struct State {
    pub buf: Buffer,
    pub at: u32,
    pub bytes: usize,
    pub draft_end: u64,
}

struct Part<'a> {
    buffer: &'a Buffer,
    offset: usize,
    len: usize,
}

const ROW: usize = 256 * 2; // a key or value row of one head (bf16)

/// The drafter's committed taps a state needs: ring slots [0, at) until
/// the ring wraps, then all of it (upstream snapshot.zig:26  ringBytes).
fn ring_bytes(d: &Draft, at: u32) -> usize {
    (at as usize).min(d.graph.config.window as usize) * d.graph.config.tap_width() as usize * 2
}

/// The state's byte walk (upstream snapshot.zig:30  parts): the pool's
/// committed spans, every cache's per-head visible rows, and the drafter's
/// ring.
fn parts<'a>(
    r: &'a Runner,
    draft: Option<&'a Draft>,
    at: u32,
    list: &mut Vec<Part<'a>>,
) -> Result<(), Error> {
    for layer in 0..r.gdn_layers() {
        for recurrent in [true, false] {
            let span = r
                .committed_span(layer, 0, recurrent)
                .map_err(|_| Error::BadDraftContext)?;
            list.push(Part {
                buffer: r.gdn_buffer(&span),
                offset: span.offset,
                len: span.bytes,
            });
        }
    }
    let slots = r.slots() as usize;
    let cache_layers = r.cache_layers(slots);
    for layer in 0..cache_layers {
        for slot in 0..slots {
            let (keys, keys_off, values, values_off, capacity, key_stride, value_stride) =
                r.cache_ref(layer * slots + slot);
            for (buffer, offset, stride) in [
                (keys, keys_off, key_stride),
                (values, values_off, value_stride),
            ] {
                let head_stride =
                    if stride == 0 { capacity as usize * 256 } else { stride as usize } * 2;
                for head in 0..r.kv_heads() {
                    list.push(Part {
                        buffer,
                        offset: offset + head * head_stride,
                        len: at as usize * ROW,
                    });
                }
            }
        }
    }
    if let Some(d) = draft {
        list.push(Part {
            buffer: &d.pending,
            offset: 0,
            len: ring_bytes(d, at),
        });
    }
    Ok(())
}

/// Bytes of a state after `at` tokens (upstream snapshot.zig:33  bytes).
pub fn bytes(r: &Runner, draft: Option<&Draft>, at: u32) -> usize {
    let gdn = r.gdn_layers() * (r.gdn_state_bytes() + r.gdn_conv_bytes());
    let kv = r.cache_layers(r.slots() as usize)
        * r.slots() as usize
        * 2
        * r.kv_heads()
        * at as usize
        * 256
        * 2;
    gdn + kv + match draft {
        Some(d) => ring_bytes(d, at),
        None => 0,
    }
}

/// Every part between the live state and `st`, in one blit pass on the
/// model's queue (upstream snapshot.zig:38  copy).
fn copy(
    r: &Runner,
    draft: Option<&Draft>,
    st: &State,
    to_state: bool,
) -> Result<(), Error> {
    let mut list: Vec<Part<'_>> = Vec::new();
    parts(r, draft, st.at, &mut list)?;
    let mut total = 0usize;
    for p in &list {
        if p.offset % 4 != 0 || p.len % 4 != 0 {
            // blits copy 4-byte words
            return Err(Error::SnapshotAlignment);
        }
        total += p.len;
    }
    if total != st.bytes {
        return Err(Error::SnapshotSize);
    }
    let queue = r.queue_handle();
    let cb = CommandBuffer::from_queue(&queue);
    let blit = OwnedBlit::blit(cb.clone());
    let mut off = 0usize;
    for p in &list {
        if p.len > 0 {
            if to_state {
                blit.copy(p.buffer, p.offset, &st.buf, off, p.len);
            } else {
                blit.copy(&st.buf, off, p.buffer, p.offset, p.len);
            }
        }
        off += p.len;
    }
    blit.end();
    cb.commit();
    cb.wait();
    if cb.failure().is_some() {
        return Err(Error::SnapshotGpuFailure);
    }
    Ok(())
}

impl Runner {
    /// The live state after `at` prompt tokens, copied once the prompt pass
    /// stands at `at` with its GPU work done (upstream snapshot.zig:56
    /// save).
    pub fn save(&mut self, draft: Option<&mut Draft>, at: u32) -> Result<State, Error> {
        let d_end = match draft.as_deref() {
            Some(d) => {
                if d.committed_end != at as u64 {
                    return Err(Error::NotAtMark);
                }
                d.committed_end
            }
            None => 0,
        };
        if at == 0
            || self.state().0
            || self.state().1
            || self.offset(0) != at
        {
            return Err(Error::NotAtMark);
        }
        let device = self.device();
        let n = bytes(self, draft.as_deref(), at);
        let buf = device.buffer_with_options(n, options());
        let st = State {
            buf,
            at,
            bytes: n,
            draft_end: d_end,
        };
        copy(self, draft.as_deref(), &st, true)?;
        Ok(st)
    }

    /// The live state becomes `st`'s: the next chunk starts there, and the
    /// drafter rebuilds from the taps (upstream snapshot.zig:68  restore).
    pub fn restore(&mut self, mut draft: Option<&mut Draft>, st: &State) -> Result<(), Error> {
        if st.bytes != bytes(self, draft.as_deref(), st.at) || st.at > self.capacity() {
            return Err(Error::SnapshotLayout);
        }
        self.reset(0).map_err(|_| Error::SnapshotGpuFailure)?;
        if let Some(d) = draft.as_deref_mut() {
            d.reset().map_err(|_| Error::BadDraftContext)?;
        }
        copy(self, draft.as_deref(), st, false)?;
        self.set_offset(0, st.at);
        if let Some(d) = draft {
            d.committed_end = st.draft_end;
        }
        Ok(())
    }
}

/// A state's drop (upstream snapshot.zig:78  drop — the port's buffers
/// drop with the struct; the caller drops the State).
impl Drop for State {
    fn drop(&mut self) {
        // the buf drops with the struct
    }
}
