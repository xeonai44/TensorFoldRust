//! Exact pinned-host copies of a HIP stream's positional KV prefix, independent of
//! the stream's reusable slot.
//!
//! Host subset of `zig/src/families/lighton_ocr/backend/hip/snapshot.zig`
//! (61 lines): the byte formula (`bytes`), the head-major copy plan (`each`) and
//! both host tests. `save`/`restore`/`drop`'s GPU host-buffer copies, `drain`'s
//! device synchronization and the HIP memory calls stay device gaps.

use crate::config::Config;

/// Why a snapshot plan was refused (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotAtMark,
    BadReuse,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotAtMark => "NotAtMark",
            Error::BadReuse => "BadReuse",
        })
    }
}

impl std::error::Error for Error {}

/// One contiguous device-to-host copy run.
///
/// Upstream: the `{ device, offset, count }` triples the test's `Recorder` records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub device: u64,
    pub offset: usize,
    pub count: usize,
}

/// The facts `each` reads from the HIP text model: its config, window, slot count
/// and per-slot/layer key and value device addresses.
pub trait Model {
    fn config(&self) -> &Config;
    fn context(&self) -> usize;
    fn slots(&self) -> usize;
    fn key(&self, slot: usize, layer: usize) -> u64;
    fn value(&self, slot: usize, layer: usize) -> u64;
}

/// Bytes a saved prefix at `at` positions takes in the host buffer.
///
/// Upstream: `snapshot.zig:9  pub fn bytes`.
#[must_use]
pub fn bytes(c: &Config, at: u32) -> u64 {
    u64::from(c.layers) * 2 * u64::from(at) * u64::from(c.kv_width()) * 2
}

/// Head-major caches keep each head's prefix apart; copying one contiguous
/// `at * kv_width` span would include stale rows between head prefixes.
///
/// Upstream: `snapshot.zig:38  fn each`.
///
/// # Errors
/// [`Error::NotAtMark`] when `at` is zero or past the context, or `slot` is past
/// the model's slots; any error returned by `sink`.
pub fn each<M: Model + ?Sized, F>(m: &M, slot: usize, at: u32, sink: &mut F) -> Result<(), Error>
where
    F: FnMut(Run) -> Result<(), Error>,
{
    let c = m.config();
    if at == 0 || at as usize > m.context() || slot >= m.slots() {
        return Err(Error::NotAtMark);
    }
    let head_dim = c.head_dim as u64;
    let context = m.context() as u64;
    let count = at as usize * c.head_dim as usize * 2;
    let mut offset = 0usize;
    for layer in 0..c.layers as usize {
        for dev in [m.key(slot, layer), m.value(slot, layer)] {
            for head in 0..c.kv_heads as u64 {
                sink(Run {
                    device: dev + head * context * head_dim * 2,
                    offset,
                    count,
                })?;
                offset += count;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SAMPLE;

    struct RealModel {
        c: Config,
        context: usize,
        slots: usize,
    }

    impl RealModel {
        fn sample() -> RealModel {
            RealModel {
                c: Config::parse(SAMPLE.as_bytes()).unwrap(),
                context: 8208,
                slots: 2,
            }
        }
    }

    impl Model for RealModel {
        fn config(&self) -> &Config {
            &self.c
        }
        fn context(&self) -> usize {
            self.context
        }
        fn slots(&self) -> usize {
            self.slots
        }
        fn key(&self, slot: usize, layer: usize) -> u64 {
            4096 + (layer * 2 * self.slots + slot) as u64
                * self.context as u64
                * u64::from(self.c.kv_width())
                * 2
        }
        fn value(&self, slot: usize, layer: usize) -> u64 {
            self.key(slot, layer)
                + self.slots as u64 * self.context as u64 * u64::from(self.c.kv_width()) * 2
        }
    }

    /// Mirrors `snapshot.zig:47  test "LightOnOCR HIP snapshot bytes include every layer key and value"`.
    #[test]
    fn lightonocr_hip_snapshot_bytes_include_every_layer_key_and_value() {
        let m = RealModel::sample();
        let c = &m.c;
        assert_eq!(28 * 2 * 128 * 1024 * 2, bytes(c, 128));
        assert_eq!(0, bytes(c, 0));
    }

    /// Mirrors `snapshot.zig:52  test "LightOnOCR HIP snapshots skip uncommitted rows between head prefixes"`.
    #[test]
    fn lightonocr_hip_snapshots_skip_uncommitted_rows_between_head_prefixes() {
        let model = RealModel::sample();
        let c = &model.c;
        let mut runs: Vec<Run> = Vec::new();
        {
            let mut recorder = |run: Run| {
                runs.push(run);
                Ok(())
            };
            each(&model, 1, 256, &mut recorder).unwrap();
            assert_eq!(Err(Error::NotAtMark), each(&model, 2, 256, &mut recorder));
            // Port-added: the zero/past-context marks are refused as well.
            assert_eq!(Err(Error::NotAtMark), each(&model, 0, 0, &mut recorder));
            assert_eq!(Err(Error::NotAtMark), each(&model, 0, 8209, &mut recorder));
        }
        assert_eq!(28 * 2 * 8, runs.len());
        let head_bytes = 256 * 128 * 2;
        assert_eq!(
            Run {
                device: model.key(1, 0),
                offset: 0,
                count: head_bytes
            },
            runs[0]
        );
        assert_eq!(
            Run {
                device: model.key(1, 0) + 8208 * 128 * 2,
                offset: head_bytes,
                count: head_bytes
            },
            runs[1]
        );
        assert_eq!(
            Run {
                device: model.value(1, 0),
                offset: 8 * head_bytes,
                count: head_bytes
            },
            runs[8]
        );
        let last = runs[runs.len() - 1];
        assert_eq!(model.value(1, 27) + 7 * 8208 * 128 * 2, last.device);
        assert_eq!(bytes(c, 256), (last.offset + last.count) as u64);
        // Port-added: a sink error propagates immediately.
        let mut fail = |_: Run| Err(Error::BadReuse);
        assert_eq!(Err(Error::BadReuse), each(&model, 0, 1, &mut fail));
    }
}
