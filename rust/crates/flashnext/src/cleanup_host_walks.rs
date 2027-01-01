//! Host-only cleanup walks from `zig/src/families/flashnext/owned_test.zig`.
//!
//! Upstream walks ported: `:57` (owned prefix drains queues before releasing
//! every successful object once) and `:101` (the pair owns borrowed aliases
//! until all queue work is drained, then closes its endpoint). Walk `:71`
//! drives Zig's `FailingAllocator` to fail publication in `Owner.keep`; safe
//! Rust has no fallible per-container allocator seam, so that allocator-
//! failure-only walk is left as a documented exclusion.
//!
//! Labelled adaptations: Objective-C/Metal resource handles are replaced by
//! token counters in a shared `Record` (no device, shader, Objective-C pool or
//! Metal buffer is opened); `run_cleanup.drop` is modelled over the fields the
//! walk's `Run` shape carries (`closed`, `tp`, `objects`, `queue`, `held`),
//! with the compile-time optional `prepareTpDrop`/`fsr`/`tfq3` branches not
//! present. `load_prefix::build` is the real production function.

use std::cell::RefCell;
use std::rc::Rc;

use crate::load_prefix::{Prefix, build};

#[derive(Default)]
struct Record {
    waits: u32,
    queue_releases: u32,
    early_release: bool,
    released: [u32; 4],
}

type Shared = Rc<RefCell<Record>>;

#[derive(Clone)]
struct Object {
    id: usize,
    record: Shared,
}

impl Object {
    fn deinit(&self) {
        let mut r = self.record.borrow_mut();
        if r.waits == 0 {
            r.early_release = true;
        }
        r.released[self.id] += 1;
    }
}

struct Queue {
    record: Shared,
}

impl Queue {
    fn wait(&self) {
        self.record.borrow_mut().waits += 1;
    }

    fn deinit(&self) {
        self.record.borrow_mut().queue_releases += 1;
    }
}

enum Entry {
    Queue(Queue),
    Object(Object),
}

/// Host stand-in for `core/owned.zig`'s `Owner(Fake)`: kept entries drain
/// queues first, then release last-first.
#[derive(Default)]
struct Owner {
    entries: Vec<Entry>,
}

impl Owner {
    fn keep_queue(&mut self, record: Shared) {
        self.entries.push(Entry::Queue(Queue { record }));
    }

    fn keep_object(&mut self, object: Object) {
        self.entries.push(Entry::Object(object));
    }

    fn drain(&self) {
        for entry in &self.entries {
            if let Entry::Queue(q) = entry {
                q.wait();
            }
        }
    }

    fn release(&mut self) {
        for entry in self.entries.drain(..).rev() {
            match entry {
                Entry::Object(o) => o.deinit(),
                Entry::Queue(q) => q.deinit(),
            }
        }
    }

    fn deinit(&mut self) {
        self.drain();
        self.release();
    }
}

struct Build {
    owner: Owner,
    record: Shared,
    tokens: [usize; 3],
}

impl Build {
    fn construct(&mut self) -> Result<(), &'static str> {
        self.owner.keep_queue(self.record.clone());
        for id in self.tokens {
            self.owner.keep_object(Object {
                id,
                record: self.record.clone(),
            });
        }
        Err("LaterConstructorFailure")
    }
}

impl Prefix for Build {
    type Error = &'static str;

    fn deinit(&mut self) {
        self.owner.deinit();
    }
}

/// Upstream: `owned_test.zig:57`.
#[test]
fn flash_next_cleanup_owned_prefix_drains_queues_before_releasing_every_successful_object_once() {
    let record: Shared = Rc::new(RefCell::new(Record::default()));
    let mut state = Build {
        owner: Owner::default(),
        record: record.clone(),
        tokens: [0, 1, 2],
    };
    let result = build(&mut state, (), |_, b| b.construct());
    assert_eq!(Err("LaterConstructorFailure"), result);
    {
        let r = record.borrow();
        for t in r.released.iter().take(3) {
            assert_eq!(1, *t);
        }
        assert!(!r.early_release);
        assert_eq!(1, r.waits);
        assert_eq!(1, r.queue_releases);
    }
    Prefix::deinit(&mut state);
    assert_eq!(1, record.borrow().queue_releases);
}

struct Pair {
    wbuf: Object,
    one: Object,
    pick_tmp: Object,
    stopped: bool,
    closed: bool,
}

impl Pair {
    fn stop_service(&mut self) {
        self.stopped = true;
    }

    fn deinit(&mut self) {
        let r = self.pick_tmp.record.borrow();
        assert!(self.stopped && r.waits > 0);
        drop(r);
        self.pick_tmp.deinit();
        self.one.deinit();
        self.wbuf.deinit();
        self.closed = true;
    }
}

struct Follow {
    left: Vec<usize>,
}

impl Follow {
    fn leave(&mut self, object: &Object) {
        self.left.push(object.id);
    }
}

struct CleanupRun {
    closed: bool,
    tp: Option<Pair>,
    objects: Owner,
    queue: Queue,
    held: Vec<Object>,
    follow: Option<Follow>,
    rows_cleanup_calls: u32,
    rows_cleanup_pending: bool,
    wide_pipes: [u32; 2],
    files: Vec<i32>,
}

/// Host model of `run_cleanup.zig:4 drop` for the fields the walk carries.
fn drop_run(r: &mut CleanupRun) -> Option<Pair> {
    if r.closed {
        return None;
    }
    r.closed = true;
    if let Some(t) = r.tp.as_mut() {
        t.stop_service();
    }
    r.objects.drain();
    r.queue.wait();
    while let Some(b) = r.held.pop() {
        if let Some(f) = r.follow.as_mut() {
            f.leave(&b);
        }
        if let Some(t) = r.tp.as_ref() {
            if b.id == t.wbuf.id || b.id == t.one.id || b.id == t.pick_tmp.id {
                continue;
            }
        }
        b.deinit();
    }
    if r.rows_cleanup_pending {
        r.rows_cleanup_pending = false;
        r.rows_cleanup_calls += 1;
    }
    for pipe in &mut r.wide_pipes {
        if *pipe != 0 {
            *pipe = 0;
        }
    }
    r.objects.release();
    r.files.clear();
    r.queue.deinit();
    let mut pair = r.tp.take();
    if let Some(t) = pair.as_mut() {
        t.deinit();
    }
    pair
}

/// Upstream: `owned_test.zig:101`.
#[test]
fn flash_next_cleanup_the_pair_owns_borrowed_aliases_until_all_queue_work_is_drained_then_closes_its_endpoint()
 {
    let record: Shared = Rc::new(RefCell::new(Record::default()));
    let object = |id: usize| Object {
        id,
        record: record.clone(),
    };
    let mut run = CleanupRun {
        closed: false,
        tp: Some(Pair {
            wbuf: object(0),
            one: object(1),
            pick_tmp: object(2),
            stopped: false,
            closed: false,
        }),
        objects: Owner::default(),
        queue: Queue {
            record: record.clone(),
        },
        held: vec![object(0), object(1), object(2), object(3)],
        follow: None,
        rows_cleanup_calls: 0,
        rows_cleanup_pending: false,
        wide_pipes: [0, 0],
        files: Vec::new(),
    };
    let pair = drop_run(&mut run).expect("pair closed");
    {
        let r = record.borrow();
        for t in &r.released {
            assert_eq!(1, *t);
        }
        assert!(!r.early_release);
        assert_eq!(1, r.queue_releases);
        assert_eq!(1, r.waits);
    }
    assert!(pair.stopped && pair.closed);
    assert!(run.tp.is_none());
    assert_eq!(0, run.rows_cleanup_calls);
}
