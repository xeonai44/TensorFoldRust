//! Rejection restores every pocket component, including changes to old
//! neurons during a repair.
//!
//! Port of `zig/src/living/commit_test.zig` (143 lines).

use std::cell::Cell;
use std::rc::Rc;

use crate::families;
use crate::family::{Family, Layers, Layout};
use crate::pocket::{Buffers, Key, Learned, Mode, PocketHost};
use crate::pocket_load::PocketLoadHost;
use crate::pocket_mark::hash;
use crate::pocket_save::PocketSaveHost;

/// A host that accepts every upload.
struct Host;

impl PocketHost for Host {
    type Error = ();

    fn pocket(&mut self, _: u32, _: &[f32], _: &[f32], _: usize) -> Result<(), ()> {
        Ok(())
    }

    fn pocket_swiglu(
        &mut self,
        _: u32,
        _: &[f32],
        _: &[f32],
        _: &[f32],
        _: usize,
    ) -> Result<(), ()> {
        Ok(())
    }
}

/// A host that reads two learned layers or refuses.
struct ReadHost {
    fail: bool,
    hidden: usize,
}

impl PocketLoadHost for ReadHost {
    type Error = ();

    fn layout(&self) -> Layout {
        let mut has = Layers::empty();
        has.set(0);
        has.set(1);
        Layout::from_experts(self.hidden, 64, 3, has)
    }

    fn pocket_read(&mut self, _: usize, _: &mut [f32], _: &mut [f32]) -> Result<usize, ()> {
        if self.fail {
            Err(())
        } else {
            Ok(0)
        }
    }

    fn pocket_read_swiglu(
        &mut self,
        _: usize,
        gate: &mut [f32],
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, ()> {
        if self.fail {
            return Err(());
        }
        gate.fill(0.0);
        up.fill(0.0);
        down.fill(0.0);
        gate[0] = 16.0;
        up[0] = 1.0;
        down[0] = 1.0;
        Ok(1)
    }
}

/// A host that loads and uploads, refusing uploads on demand.
struct DeleteHost {
    fails: Rc<Cell<bool>>,
    hidden: usize,
}

impl PocketLoadHost for DeleteHost {
    type Error = UploadFailed;

    fn layout(&self) -> Layout {
        ReadHost {
            fail: false,
            hidden: self.hidden,
        }
        .layout()
    }

    fn pocket_read(&mut self, _: usize, _: &mut [f32], _: &mut [f32]) -> Result<usize, UploadFailed> {
        Err(UploadFailed)
    }

    fn pocket_read_swiglu(
        &mut self,
        _: usize,
        _: &mut [f32],
        _: &mut [f32],
        _: &mut [f32],
    ) -> Result<usize, UploadFailed> {
        Err(UploadFailed)
    }
}

impl PocketHost for DeleteHost {
    type Error = UploadFailed;

    fn pocket(&mut self, _: u32, _: &[f32], _: &[f32], _: usize) -> Result<(), UploadFailed> {
        if self.fails.get() {
            Err(UploadFailed)
        } else {
            Ok(())
        }
    }

    fn pocket_swiglu(
        &mut self,
        _: u32,
        _: &[f32],
        _: &[f32],
        _: &[f32],
        _: usize,
    ) -> Result<(), UploadFailed> {
        if self.fails.get() {
            Err(UploadFailed)
        } else {
            Ok(())
        }
    }
}

#[derive(Debug)]
struct UploadFailed;

impl std::fmt::Display for UploadFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("upload failed")
    }
}

impl std::error::Error for UploadFailed {}

impl From<crate::pocket_shrink::Error> for UploadFailed {
    fn from(_: crate::pocket_shrink::Error) -> UploadFailed {
        UploadFailed
    }
}

/// A writer that changes the gate row it is handed.
struct ChangedSave;

impl PocketSaveHost for ChangedSave {
    type Error = ();

    fn pocket_save(
        &mut self,
        _: &[usize],
        _: usize,
        _: &mut [f32],
        _: &mut [f32],
    ) -> Result<usize, ()> {
        Ok(1)
    }

    fn pocket_save_swiglu(
        &mut self,
        _: &[usize],
        _: usize,
        gate: &mut [f32],
        _: &mut [f32],
        _: &mut [f32],
    ) -> Result<usize, ()> {
        gate[0] += 1.0;
        Ok(1)
    }
}

fn learned() -> Learned {
    Learned {
        slot: 0,
        neuron: 0,
        key: Key::Reply,
        start: 0,
        count: 1,
        subject: 7,
        lesson: 1,
    }
}

/// One family's walks.
fn cases(family: Family) {
    let group = family.quant.group;
    // 1. a rejected repair restores every component
    {
        let mut p = Buffers::new(group, family.neurons, 1);
        p.mode = Mode::Reply;
        p.moe.push(3);
        let n = family.neurons * p.hidden;
        p.up[..n].fill(0.125);
        p.down[..n].fill(0.125);
        p.gate[..n].fill(0.125);
        p.used[0] = 1;
        p.learned.push(learned());
        p.pos.push(0x3f80);
        p.mark().expect("marked");
        p.gate[0] = 7.0;
        p.up[0] = 8.0;
        p.down[0] = 9.0;
        p.used[0] = 2;
        p.learned[0].lesson = 77;
        p.pos[0] = 0;
        p.retired_lessons.push(1);
        p.undo(&mut Host, &family).expect("undone");
        assert_eq!(p.gate[0], 0.125);
        assert_eq!(p.up[0], 0.125);
        assert_eq!(p.down[0], 0.125);
        assert_eq!(p.used[0], 1);
        assert_eq!(p.learned[0].lesson, 1);
        assert_eq!(p.pos[0], 0x3f80);
        assert_eq!(p.retired_lessons.len(), 0);
    }
    // 2. a failed initial read publishes nothing; a retry rereads
    {
        let mut p = Buffers::new(group, family.neurons, 0);
        let mut host = ReadHost {
            fail: true,
            hidden: group,
        };
        assert!(crate::pocket_load::load(&mut p, &mut host, &family).is_err());
        assert_eq!(p.used.len(), 0);
        assert_eq!(p.moe.len(), 0);
        assert_eq!(p.learned.len(), 0);
        assert!(!p.snap.valid);
        host.fail = false;
        crate::pocket_load::load(&mut p, &mut host, &family).expect("loaded");
        assert_eq!(p.used, [1, 1]);
    }
    // 3. a SwiGLU delete retains gates and metadata until the put-back lands
    {
        let mut p = Buffers::new(group, family.neurons, 0);
        let mut read = ReadHost {
            fail: false,
            hidden: group,
        };
        crate::pocket_load::load(&mut p, &mut read, &family).expect("loaded");
        p.learned.push(learned());
        let before = hash(&p);
        let fails = Rc::new(Cell::new(false));
        let mut host = DeleteHost {
            fails: fails.clone(),
            hidden: group,
        };
        assert_eq!(
            crate::pocket_forget::forget(&mut p, &mut host, &family, &[[0, 0]]).expect("forgotten"),
            1
        );
        assert!(crate::pocket_forget::pending(&p));
        assert_eq!(p.used[0], 0);
        fails.set(true);
        assert!(crate::pocket_forget::unforget(&mut p, &mut host, &family).is_err());
        assert!(crate::pocket_forget::stale(&p));
        assert_eq!(before, hash(&p));
        assert_eq!(p.learned[0].lesson, 1);
        fails.set(false);
        crate::pocket_forget::unforget(&mut p, &mut host, &family).expect("put back");
        assert!(!crate::pocket_forget::pending(&p) && !crate::pocket_forget::stale(&p));
        assert_eq!(before, hash(&p));
    }
    // 4. a writer that changes the judged form marks the learner stale
    {
        let mut p = Buffers::new(group, family.neurons, 0);
        let mut read = ReadHost {
            fail: false,
            hidden: group,
        };
        crate::pocket_load::load(&mut p, &mut read, &family).expect("loaded");
        assert!(matches!(
            crate::pocket_save::save(&mut p, &mut ChangedSave, &family),
            Err(crate::pocket_save::SaveError::PocketSavedDifferently)
        ));
        assert!(p.saved_mismatch);
    }
    // 5. a failed replacement stays pending until every earlier neuron is back
    {
        let mut p = Buffers::new(group, family.neurons, 0);
        let mut read = ReadHost {
            fail: false,
            hidden: group,
        };
        crate::pocket_load::load(&mut p, &mut read, &family).expect("loaded");
        let before = hash(&p);
        let fails = Rc::new(Cell::new(true));
        let mut host = DeleteHost {
            fails: fails.clone(),
            hidden: group,
        };
        assert!(p.retire(&mut host, &family, &[[0, 0], [0, 0], [1, 0]]).is_err());
        assert!(p.retire_pending);
        assert!(p.mark().is_err());
        fails.set(false);
        p.unretire(&mut host, &family).expect("put back");
        assert!(!p.retire_pending);
        assert_eq!(before, hash(&p));
    }
}

#[test]
fn a_rejected_repair_restores_every_pocket_component() {
    for family in [families::QWEN4_EXP, families::QWEN3_5] {
        cases(family);
    }
}
