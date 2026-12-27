//! Gated CUDA-event + wall-clock profiler for Hy4-flash: host buckets, keys
//! and environment switch.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/prof.zig` (275 lines). CUDA events,
//! `nowNs` (clock_gettime), `Prof` device buffers and the `finish`/`flush`
//! log walk stay gaps; the bucket/key names and `enabled` are complete.

use tensorfold_core::environment::Error as EnvError;
use tensorfold_core::environment_read;

/// Upstream: `prof.zig:9  pub const max_marks`.
pub const MAX_MARKS: usize = 1024;
/// Upstream: `prof.zig:10  const flush_every`.
pub const FLUSH_EVERY: usize = 32;

/// The profiler's refusal (upstream `sys.environment.read`'s error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidEnvironment")
    }
}

impl std::error::Error for Error {}

impl From<EnvError> for Error {
    fn from(_: EnvError) -> Self {
        Error::InvalidEnvironment
    }
}

/// Upstream: `prof.zig:12  pub const Bucket`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Bucket {
    Embed = 0,
    Ihc = 1,
    EngGpu = 2,
    EngComm = 3,
    Qkv = 4,
    Idx = 5,
    AttnQmmf = 6,
    AttnMla = 7,
    AttnComm = 8,
    L0Ffn = 9,
    MoeRoute = 10,
    MoeDs = 11,
    MoeExpUp = 12,
    MoeExpDn = 13,
    MoeComb = 14,
    MoeLup = 15,
    MlpComm = 16,
    Lmhead = 17,
    SaveHid = 18,
    Argmax = 19,
    HeadComm = 20,
    DflyFuse = 21,
    DflyQkv = 22,
    DflyMla = 23,
    DflyAttnMm = 24,
    DflyMlpMm = 25,
    DflyComm = 26,
    DflyBnd = 27,
    DflyHc = 28,
    DflyHcComm = 29,
    DflyLmhead = 30,
    DflyArgmaxComm = 31,
}

impl Bucket {
    /// Upstream: `Bucket.count = 32`.
    pub const COUNT: usize = 32;

    /// Index as `@backingInt` reads it.
    #[must_use]
    pub fn index(self) -> usize {
        self as usize
    }

    /// The bucket at `index` (`0..COUNT`), or `None` past the table.
    #[must_use]
    pub fn from_index(index: usize) -> Option<Bucket> {
        const ALL: [Bucket; Bucket::COUNT] = [
            Bucket::Embed,
            Bucket::Ihc,
            Bucket::EngGpu,
            Bucket::EngComm,
            Bucket::Qkv,
            Bucket::Idx,
            Bucket::AttnQmmf,
            Bucket::AttnMla,
            Bucket::AttnComm,
            Bucket::L0Ffn,
            Bucket::MoeRoute,
            Bucket::MoeDs,
            Bucket::MoeExpUp,
            Bucket::MoeExpDn,
            Bucket::MoeComb,
            Bucket::MoeLup,
            Bucket::MlpComm,
            Bucket::Lmhead,
            Bucket::SaveHid,
            Bucket::Argmax,
            Bucket::HeadComm,
            Bucket::DflyFuse,
            Bucket::DflyQkv,
            Bucket::DflyMla,
            Bucket::DflyAttnMm,
            Bucket::DflyMlpMm,
            Bucket::DflyComm,
            Bucket::DflyBnd,
            Bucket::DflyHc,
            Bucket::DflyHcComm,
            Bucket::DflyLmhead,
            Bucket::DflyArgmaxComm,
        ];
        ALL.get(index).copied()
    }
}

/// Upstream: `prof.zig:51  pub const Kind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    #[default]
    None = 0,
    Target = 1,
    Dfly = 2,
}

/// Upstream: `prof.zig:53  pub const Key`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Key {
    pub kind: Kind,
    pub rows: usize,
    pub parts: usize,
    pub mode: usize,
}

impl Key {
    /// Upstream: `prof.zig:59  Key.eql`.
    #[must_use]
    pub fn eql(a: Key, b: Key) -> bool {
        a.kind == b.kind && a.rows == b.rows && a.parts == b.parts && a.mode == b.mode
    }
}

/// `TF_HY4_PROF`, default false (`prof.zig:70  pub fn enabled`).
///
/// # Errors
/// [`Error::InvalidEnvironment`] for an unparsable value.
pub fn enabled() -> Result<bool, Error> {
    Ok(environment_read::read::<bool>("TF_HY4_PROF", false)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: pins the 32-bucket table, key equality and mark capacity
    /// from the host half of `prof.zig`.
    #[test]
    fn port_added_buckets_and_keys() {
        assert_eq!(Bucket::COUNT, 32);
        assert_eq!(MAX_MARKS, 1024);
        assert_eq!(FLUSH_EVERY, 32);
        for i in 0..Bucket::COUNT {
            let b = Bucket::from_index(i).expect("bucket");
            assert_eq!(b.index(), i);
        }
        assert!(Bucket::from_index(32).is_none());
        assert_eq!(Bucket::Embed.index(), 0);
        assert_eq!(Bucket::DflyArgmaxComm.index(), 31);
        assert_eq!(Kind::None as u8, 0);
        assert_eq!(Kind::Target as u8, 1);
        assert_eq!(Kind::Dfly as u8, 2);
        let k = Key {
            kind: Kind::Target,
            rows: 4,
            parts: 2,
            mode: 1,
        };
        assert!(Key::eql(k, k));
        assert!(!Key::eql(
            k,
            Key {
                mode: 0,
                ..k
            }
        ));
        assert_eq!(Key::default().kind, Kind::None);
    }
}
