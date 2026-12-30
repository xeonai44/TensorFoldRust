//! LFM3-VL's tower scratch and projected-row buffer join the served model's
//! residency set at open, or the open stops.
//!
//! Port of `zig/src/families/lfm3/vision_residency.zig` (16 lines). Both
//! upstream walks in `vision_residency_test.zig` (91 lines, tests at `:54`
//! and `:74`) are mirrored over the already-ported residency owner and
//! counting fake set in `tensorfold-metal` (`crates/metal/src/resident.rs`).
//!
//! Labelled adaptations:
//! - Upstream's `anytype` `resident` becomes [`TryAddNow`]; the already-ported
//!   `tensorfold_metal::resident::ResidentFor` implements it by forwarding to
//!   its inherent `try_add_now` (macOS-gated with the Metal host crate).
//! - `problem: *[]const u8` is `&mut String` (the repo's refusal-wording
//!   convention); a refusal stores [`REFUSAL`], success leaves it untouched.
//! - The allocator parameter is dropped: the join list is an owned `Vec` and
//!   allocation failure aborts in Rust (`Error` carries only the upstream
//!   `Lfm3VisionResidencyBudget` refusal).
//! - In the mirrored test `Owner(Fake)` is built through
//!   `ResidentFor::<Fake>::hold_under` with a [`ResidencyRuntime`] fake (the
//!   Rust owner has no public field-literal constructor) and `held.bytes`
//!   reads the added `ResidentFor::bytes()` accessor; test logging is
//!   captured by libtest rather than muted through `std.testing.log_level`.

/// The refusal wording reported when the vision buffers do not fit.
///
/// Upstream: `vision_residency.zig:4  pub const refusal`.
pub const REFUSAL: &str =
    "LFM3 vision scratch and projected image rows exceed the model's residency budget";

/// The module's refusal (upstream error name).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Lfm3VisionResidencyBudget,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::Lfm3VisionResidencyBudget => "Lfm3VisionResidencyBudget",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The bounded join seam `resident.tryAddNow(buffers)`.
pub trait TryAddNow<B> {
    fn try_add_now(&self, buffers: &[B]) -> bool;
}

#[cfg(target_os = "macos")]
impl<M: tensorfold_metal::resident::ResidencyRuntime> TryAddNow<M::Buffer>
    for tensorfold_metal::resident::ResidentFor<M>
{
    fn try_add_now(&self, buffers: &[M::Buffer]) -> bool {
        // Inherent owner method (`resident.zig:71  tryAddNow`).
        tensorfold_metal::resident::ResidentFor::try_add_now(self, buffers)
    }
}

/// One bounded join of `scratch` and `rows` through `resident.try_add_now`;
/// a refusal leaves them all outside the set and stores [`REFUSAL`] in
/// `problem`.
///
/// Upstream: `vision_residency.zig:7  pub fn admit`.
///
/// # Errors
/// [`Error::Lfm3VisionResidencyBudget`] when the bounded join refuses.
pub fn admit<B: Clone, R: TryAddNow<B> + ?Sized>(
    resident: &R,
    scratch: &[B],
    rows: B,
    problem: &mut String,
) -> Result<(), Error> {
    let mut buffers = Vec::with_capacity(scratch.len() + 1);
    buffers.extend_from_slice(scratch);
    buffers.push(rows);
    if !resident.try_add_now(&buffers) {
        *problem = REFUSAL.to_owned();
        return Err(Error::Lfm3VisionResidencyBudget);
    }
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    use tensorfold_metal::resident::{
        ReserveBuffer, ResidencyRuntime, ResidencyTarget, ResidentFor,
    };

    /// Upstream: `metal.ResidencySet.GiB`.
    const GIB: u64 = tensorfold_metal::residency::GIB;

    #[derive(Clone, Copy)]
    struct FakeBuffer {
        id: *const u8,
        len: u64,
    }

    impl ReserveBuffer for FakeBuffer {
        fn key(&self) -> usize {
            self.id as usize
        }

        fn length(&self) -> u64 {
            self.len
        }
    }

    /// What the set was asked to hold, in order, and how often it committed.
    #[derive(Default)]
    struct Record {
        added: [u64; 16],
        adds: usize,
        commits: usize,
    }

    #[derive(Clone)]
    struct Set {
        record: Rc<RefCell<Record>>,
    }

    impl ResidencyTarget<FakeBuffer> for Set {
        fn add(&self, b: &FakeBuffer) {
            let mut r = self.record.borrow_mut();
            let at = r.adds;
            r.added[at] = b.len;
            r.adds = at + 1;
        }

        fn remove(&self, _: &FakeBuffer) {}

        fn commit(&self) {
            self.record.borrow_mut().commits += 1;
        }
    }

    struct FakeDevice {
        record: Rc<RefCell<Record>>,
        scratch_id: *const u8,
    }

    #[derive(Clone)]
    struct Queue;

    struct Fake;

    impl ResidencyRuntime for Fake {
        type Device = FakeDevice;
        type Queue = Queue;
        type Buffer = FakeBuffer;
        type Set = Set;

        fn residency_set(device: &FakeDevice, _capacity: usize) -> Result<Set, String> {
            Ok(Set {
                record: Rc::clone(&device.record),
            })
        }

        fn buffer(device: &FakeDevice, len: usize) -> Result<FakeBuffer, String> {
            Ok(FakeBuffer {
                id: device.scratch_id,
                len: len as u64,
            })
        }

        fn set_request_residency(_: &Set) {}
        fn queue_add(_: &Queue, _: &Set) {}
        fn queue_remove(_: &Queue, _: &Set) {}

        fn total_ram() -> Option<u64> {
            Some(256 * GIB)
        }
    }

    /// A served model holding `weights` and its scratch, 256 GiB of RAM: the
    /// set may hold 70% of it.
    fn serving(record: &Rc<RefCell<Record>>, ids: &[u8], weights: u64) -> ResidentFor<Fake> {
        let device = FakeDevice {
            record: Rc::clone(record),
            scratch_id: &ids[1],
        };
        ResidentFor::<Fake>::hold_under(
            &device,
            Queue,
            &[FakeBuffer {
                id: &ids[0],
                len: weights,
            }],
            "lfm3",
            None,
        )
        .expect("serving")
        .expect("held")
    }

    /// Mirrors `vision_residency_test.zig:54  test "LFM3 vision residency:
    /// scratch and rows that do not fit the set refuse the open and stay out"`.
    #[test]
    fn lfm3_vision_residency_scratch_and_rows_that_do_not_fit_the_set_refuse_the_open_and_stay_out()
    {
        let ids: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        let record = Rc::new(RefCell::new(Record::default()));
        let mut owner = serving(&record, &ids, 100 * GIB);
        let before = owner.bytes();
        assert_eq!(2, record.borrow().adds);
        let scratch = [
            FakeBuffer {
                id: &ids[2],
                len: 30 * GIB,
            },
            FakeBuffer {
                id: &ids[3],
                len: 30 * GIB,
            },
        ];
        let mut problem = String::new();
        assert_eq!(
            Err(Error::Lfm3VisionResidencyBudget),
            admit(
                &owner,
                &scratch,
                FakeBuffer {
                    id: &ids[4],
                    len: 30 * GIB,
                },
                &mut problem,
            )
        );
        assert_eq!(REFUSAL, problem);
        // nothing joined: the set's bytes, adds and commits are what the
        // model alone left
        assert_eq!(before, owner.bytes());
        assert_eq!(2, record.borrow().adds);
        assert_eq!(1, record.borrow().commits);
        owner.deinit();
    }

    /// Mirrors `vision_residency_test.zig:74  test "LFM3 vision residency:
    /// scratch and rows that fit join together in one committed round"`.
    #[test]
    fn lfm3_vision_residency_scratch_and_rows_that_fit_join_together_in_one_committed_round() {
        let ids: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        let record = Rc::new(RefCell::new(Record::default()));
        let mut owner = serving(&record, &ids, 100 * GIB);
        let before = owner.bytes();
        let scratch = [
            FakeBuffer {
                id: &ids[2],
                len: 10 * GIB,
            },
            FakeBuffer {
                id: &ids[3],
                len: 5 * GIB,
            },
        ];
        let mut problem = String::new();
        admit(
            &owner,
            &scratch,
            FakeBuffer {
                id: &ids[4],
                len: GIB,
            },
            &mut problem,
        )
        .expect("fits");
        assert_eq!("", problem);
        assert_eq!(before + 16 * GIB, owner.bytes());
        let r = record.borrow();
        assert_eq!(5, r.adds);
        assert_eq!(2, r.commits);
        assert_eq!(&[10 * GIB, 5 * GIB, GIB], &r.added[2..5]);
        drop(r);
        owner.deinit();
    }
}
