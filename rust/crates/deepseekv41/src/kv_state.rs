//! Shared logical KV transactions. Backends supply copies and explicit
//! physical formats.
//!
//! Port of `zig/src/families/deepseek_v41/kv_state.zig` (68 lines) and its
//! host tests `kv_state_test.zig` (86 lines). Addresses stay opaque `u64`
//! handles, as upstream; the safe [`Copier`] trait replaces the C-style
//! function pointer so tests and backends supply their own copy mechanism
//! without `unsafe`.

/// Physical encoding of a KV region.
///
/// Upstream: `kv_state.zig:3  pub const Encoding`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Bf16,
    F32,
    CudaFp8_584,
    CudaIndexFp8_132,
    MetalFp4_288,
    MetalIndexFp4_68,
}

/// Whether a region wraps like a ring or is a held carry row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionKind {
    Ring,
    Carry,
}

/// One logical KV region: its live and backup handles and row geometry.
///
/// Upstream: `kv_state.zig:4  pub const Region`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub live: u64,
    pub backup: u64,
    pub row_bytes: usize,
    pub rows: u32,
    pub kind: RegionKind,
    pub encoding: Encoding,
}

impl Region {
    /// Upstream: `kv_state.zig:12  Region.bytes`.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.row_bytes * self.rows as usize
    }
}

/// The backend's byte copy between two region handles.
///
/// Upstream: `kv_state.zig:15  pub const Copy`.
pub trait Copier {
    /// The copy's refusal (upstream `anyerror`).
    type Error;

    /// Copy `bytes` from `src` to `dst`.
    ///
    /// # Errors
    /// The backend's own copy failure.
    fn copy(&mut self, dst: u64, src: u64, bytes: usize) -> Result<(), Self::Error>;
}

/// Why a KV transaction step is refused.
///
/// Upstream: `kv_state.zig:19  State` error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error<E> {
    CacheTransactionActive,
    BadWindow,
    BadRegion,
    NoCacheTransaction,
    Copy(E),
}

impl<E: std::fmt::Display> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::CacheTransactionActive => f.write_str("CacheTransactionActive"),
            Error::BadWindow => f.write_str("BadWindow"),
            Error::BadRegion => f.write_str("BadRegion"),
            Error::NoCacheTransaction => f.write_str("NoCacheTransaction"),
            Error::Copy(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for Error<E> {}

/// The shared logical KV transaction state.
///
/// Upstream: `kv_state.zig:24  pub const State`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub position: u64,
    pub pending: Option<u32>,
}

impl State {
    /// Start a transaction for `n` tokens: back up every region first.
    ///
    /// Upstream: `kv_state.zig:29  State.begin`.
    ///
    /// # Errors
    /// An active transaction, a zero/oversized/overflowing window, a bad
    /// region geometry, or a copy failure (which leaves the transaction
    /// active).
    pub fn begin<C: Copier>(
        &mut self,
        regions: &[Region],
        c: &mut C,
        n: u32,
    ) -> Result<(), Error<C::Error>> {
        if self.pending.is_some() {
            return Err(Error::CacheTransactionActive);
        }
        if n == 0 || n > 64 || self.position > u64::MAX - u64::from(n) {
            return Err(Error::BadWindow);
        }
        for r in regions {
            if r.row_bytes.checked_mul(r.rows as usize).is_none() {
                return Err(Error::BadRegion);
            }
            if r.row_bytes == 0 || r.rows == 0 || (r.kind == RegionKind::Ring && n > r.rows) {
                return Err(Error::BadRegion);
            }
        }
        for r in regions {
            c.copy(r.backup, r.live, r.bytes()).map_err(Error::Copy)?;
        }
        self.pending = Some(n);
        Ok(())
    }

    /// Keep `count` of the pending window's positions, restoring rejected
    /// ring rows and all carries on a full rollback.
    ///
    /// Upstream: `kv_state.zig:43  State.keep`.
    ///
    /// # Errors
    /// No pending transaction, a count past the window, or a copy failure
    /// (which leaves the transaction active).
    pub fn keep<C: Copier>(
        &mut self,
        regions: &[Region],
        c: &mut C,
        count: u32,
    ) -> Result<(), Error<C::Error>> {
        let n = self.pending.ok_or(Error::NoCacheTransaction)?;
        if count > n {
            return Err(Error::BadWindow);
        }
        for r in regions {
            if count == 0 {
                c.copy(r.live, r.backup, r.bytes()).map_err(Error::Copy)?;
            } else if r.kind == RegionKind::Ring {
                // Only rejected positions were overwritten. Accepted rows stay
                // in their physical ring slots.
                for i in count..n {
                    let off = ((self.position + u64::from(i)) % u64::from(r.rows)) as usize
                        * r.row_bytes;
                    c.copy(r.live + off as u64, r.backup + off as u64, r.row_bytes)
                        .map_err(Error::Copy)?;
                }
            }
        }
        self.position += u64::from(count);
        self.pending = None;
        Ok(())
    }

    /// Restore every region, ending the transaction with no progress.
    ///
    /// Upstream: `kv_state.zig:64  State.rollback`.
    ///
    /// # Errors
    /// No pending transaction or a copy failure (which leaves the
    /// transaction active for retry).
    pub fn rollback<C: Copier>(
        &mut self,
        regions: &[Region],
        c: &mut C,
    ) -> Result<(), Error<C::Error>> {
        self.keep(regions, c, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Why the test copier fails.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum CopyError {
        CopyFailed,
    }

    impl std::fmt::Display for CopyError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("CopyFailed")
        }
    }

    const LIVE_BASE: u64 = 0;
    const BACKUP_BASE: u64 = 0x1000;

    #[derive(Default)]
    struct Fixture {
        live: [u8; 32],
        backup: [u8; 32],
        state: State,
        fail: bool,
    }

    struct TestCopier<'a> {
        live: &'a mut [u8; 32],
        backup: &'a mut [u8; 32],
        fail: bool,
    }

    impl Copier for TestCopier<'_> {
        type Error = CopyError;

        fn copy(&mut self, dst: u64, src: u64, bytes: usize) -> Result<(), Self::Error> {
            if self.fail {
                return Err(CopyError::CopyFailed);
            }
            let src_backup = src >= BACKUP_BASE;
            let dst_backup = dst >= BACKUP_BASE;
            let s = if src_backup {
                (src - BACKUP_BASE) as usize
            } else {
                src as usize
            };
            let d = if dst_backup {
                (dst - BACKUP_BASE) as usize
            } else {
                dst as usize
            };
            match (src_backup, dst_backup) {
                (false, false) => {
                    let tmp = self.live[s..s + bytes].to_vec();
                    self.live[d..d + bytes].copy_from_slice(&tmp);
                }
                (true, true) => {
                    let tmp = self.backup[s..s + bytes].to_vec();
                    self.backup[d..d + bytes].copy_from_slice(&tmp);
                }
                (true, false) => {
                    let tmp = self.backup[s..s + bytes].to_vec();
                    self.live[d..d + bytes].copy_from_slice(&tmp);
                }
                (false, true) => {
                    let tmp = self.live[s..s + bytes].to_vec();
                    self.backup[d..d + bytes].copy_from_slice(&tmp);
                }
            }
            Ok(())
        }
    }

    impl Fixture {
        fn regions() -> [Region; 2] {
            [
                Region {
                    live: LIVE_BASE,
                    backup: BACKUP_BASE,
                    row_bytes: 2,
                    rows: 8,
                    kind: RegionKind::Ring,
                    encoding: Encoding::Bf16,
                },
                Region {
                    live: LIVE_BASE + 16,
                    backup: BACKUP_BASE + 16,
                    row_bytes: 4,
                    rows: 1,
                    kind: RegionKind::Carry,
                    encoding: Encoding::Bf16,
                },
            ]
        }

        fn split(&mut self) -> (&mut State, TestCopier<'_>) {
            let Fixture {
                live,
                backup,
                state,
                fail,
            } = self;
            (
                state,
                TestCopier {
                    live,
                    backup,
                    fail: *fail,
                },
            )
        }

        fn begin(&mut self, regions: &[Region], n: u32) -> Result<(), Error<CopyError>> {
            let (state, mut copier) = self.split();
            state.begin(regions, &mut copier, n)
        }

        /// A deterministic recurrent KV writer. Position and the previous
        /// carry affect every written byte.
        fn step(&mut self, pos: u64, token: u8) {
            let at = (pos % 8 * 2) as usize;
            let carry = self.live[16];
            self.live[at] = token.wrapping_add(carry);
            self.live[at + 1] = pos as u8;
            self.live[16] = carry.wrapping_mul(3).wrapping_add(token);
        }

        fn append(&mut self, token: u8) {
            let pos = self.state.position;
            self.step(pos, token);
            self.state.position += 1;
        }

        fn window(&mut self, ids: &[u8]) -> Result<[u8; 4], Error<CopyError>> {
            let regions = Self::regions();
            self.begin(&regions, ids.len() as u32)?;
            let mut carries = [0u8; 4];
            for (i, &id) in ids.iter().enumerate() {
                let pos = self.state.position + i as u64;
                self.step(pos, id);
                carries[i] = self.live[16];
            }
            Ok(carries)
        }

        fn keep(&mut self, count: u32) -> Result<(), Error<CopyError>> {
            let regions = Self::regions();
            let (state, mut copier) = self.split();
            state.keep(&regions, &mut copier, count)
        }

        fn rollback(&mut self) -> Result<(), Error<CopyError>> {
            let regions = Self::regions();
            let (state, mut copier) = self.split();
            state.rollback(&regions, &mut copier)
        }
    }

    /// Mirrors `kv_state_test.zig:53 test "Snapshot state: partial acceptance
    /// restores rejected ring rows, including wrap, at every accepted depth"`.
    #[test]
    fn partial_acceptance_restores_rejected_ring_rows_including_wrap() {
        for accepted in 0..5u32 {
            let mut f = Fixture::default();
            for i in 0..15u32 {
                f.append(i as u8 + 1);
            }
            let mut fresh = f.live;
            let mut fresh_pos = f.state.position;
            let ids = [41u8, 42, 43, 44];
            let carries = f.window(&ids).expect("window");
            if accepted > 0 {
                f.live[16] = carries[accepted as usize - 1];
            }
            f.keep(accepted).expect("keep");
            for &id in &ids[..accepted as usize] {
                // fresh writer mirrors Fixture.append on the copied bytes
                let at = (fresh_pos % 8 * 2) as usize;
                let carry = fresh[16];
                fresh[at] = id.wrapping_add(carry);
                fresh[at + 1] = fresh_pos as u8;
                fresh[16] = carry.wrapping_mul(3).wrapping_add(id);
                fresh_pos += 1;
            }
            assert_eq!(fresh_pos, f.state.position);
            assert_eq!(&fresh, &f.live);
            f.append(77);
            let at = (fresh_pos % 8 * 2) as usize;
            let carry = fresh[16];
            fresh[at] = 77u8.wrapping_add(carry);
            fresh[at + 1] = fresh_pos as u8;
            fresh[16] = carry.wrapping_mul(3).wrapping_add(77);
            fresh_pos += 1;
            let _ = fresh_pos;
            assert_eq!(&fresh, &f.live);
        }
    }

    /// Mirrors `kv_state_test.zig:72 test "Snapshot state: resume at odd
    /// compression and window seams equals fresh KV, and dropping verification
    /// restores carry"`.
    #[test]
    fn resume_at_odd_seams_equals_fresh_kv_and_dropping_restores_carry() {
        for seam in [1usize, 7, 8, 9, 15, 16, 17] {
            let mut f = Fixture::default();
            for i in 0..seam {
                f.append(i as u8 + 1);
            }
            let snapshot_live = f.live;
            let snapshot_pos = f.state.position;
            f.window(&[90, 91, 92]).expect("window");
            f.rollback().expect("rollback");
            assert_eq!(&snapshot_live, &f.live);
            // Session payload owns every mutable byte, and the logical
            // position. No process addresses are serialized.
            let mut restored = Fixture {
                live: snapshot_live,
                state: State {
                    position: snapshot_pos,
                    ..State::default()
                },
                ..Fixture::default()
            };
            for i in seam..40 {
                restored.append(i as u8 + 1);
            }
            let mut fresh = Fixture::default();
            for i in 0..40 {
                fresh.append(i as u8 + 1);
            }
            assert_eq!(&fresh.live, &restored.live);
        }
    }

    /// Mirrors `kv_state_test.zig:89 test "Snapshot state: a failed rollback
    /// retains the transaction and retries before cursor publication"`.
    #[test]
    fn failed_rollback_retains_the_transaction_and_retries() {
        let mut f = Fixture::default();
        for i in 0..9 {
            f.append(i as u8 + 1);
        }
        let before = f.live;
        f.window(&[81, 82]).expect("window");
        f.fail = true;
        assert_eq!(
            f.rollback(),
            Err(Error::Copy(CopyError::CopyFailed))
        );
        assert_eq!(f.state.pending, Some(2));
        assert_eq!(f.state.position, 9);
        f.fail = false;
        f.rollback().expect("retry");
        assert_eq!(&before, &f.live);
        assert_eq!(f.keep(1), Err(Error::NoCacheTransaction));
    }

    /// Port-added: a second begin while one is pending is refused, and bad
    /// windows/regions fail before any backup copy.
    #[test]
    fn port_added_begin_refuses_active_bad_window_and_bad_region() {
        let mut f = Fixture::default();
        f.window(&[1, 2]).expect("window");
        assert_eq!(
            f.begin(&Fixture::regions(), 1),
            Err(Error::CacheTransactionActive)
        );
        let mut g = Fixture::default();
        assert_eq!(
            g.begin(&Fixture::regions(), 0),
            Err(Error::BadWindow)
        );
        assert_eq!(
            g.begin(&Fixture::regions(), 65),
            Err(Error::BadWindow)
        );
        let zero = [Region {
            row_bytes: 0,
            ..Fixture::regions()[0]
        }];
        assert_eq!(g.begin(&zero, 1), Err(Error::BadRegion));
        let too_many = [Region {
            rows: 1,
            ..Fixture::regions()[0]
        }];
        assert_eq!(g.begin(&too_many, 2), Err(Error::BadRegion));
    }
}
