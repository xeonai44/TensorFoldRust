//! A served model's buffers in one residency set, kept wired by the server's
//! idle keepalive, inside its load limit.
//!
//! Port of `zig/src/metal/resident.zig` (502 lines). Zig's comptime
//! `Owner(Metal)` / `Held(Set, Buf)` become the [`ResidencyRuntime`] trait and
//! the generic [`Held`]/[`ResidentFor`] types; `Resident` is the Metal alias.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::device::{Buffer, Device, Queue};
use crate::residency::{self, ResidencySet};
use crate::{MTLResourceOptions, keepalive};

/// A buffer that can join a residency set: its identity key and byte length.
pub trait ReserveBuffer: Clone {
    fn key(&self) -> usize;
    fn length(&self) -> u64;
}

/// The set operations `Held` asks of its target.
pub trait ResidencyTarget<B> {
    fn add(&self, buffer: &B);
    fn remove(&self, buffer: &B);
    fn commit(&self);
}

impl ReserveBuffer for Buffer {
    fn key(&self) -> usize {
        self.id() as usize
    }

    fn length(&self) -> u64 {
        self.len() as u64
    }
}

impl ResidencyTarget<Buffer> for ResidencySet {
    fn add(&self, buffer: &Buffer) {
        ResidencySet::add(self, buffer);
    }

    fn remove(&self, buffer: &Buffer) {
        ResidencySet::remove(self, buffer);
    }

    fn commit(&self) {
        ResidencySet::commit(self);
    }
}

/// The Metal side of [`ResidentFor`] (upstream's comptime `Metal` type).
pub trait ResidencyRuntime {
    type Device;
    type Queue: Clone;
    type Buffer: ReserveBuffer;
    type Set: ResidencyTarget<Self::Buffer> + Clone;

    fn residency_set(device: &Self::Device, capacity: usize) -> Result<Self::Set, String>;
    fn buffer(device: &Self::Device, len: usize) -> Result<Self::Buffer, String>;
    fn set_request_residency(set: &Self::Set);
    fn queue_add(queue: &Self::Queue, set: &Self::Set);
    fn queue_remove(queue: &Self::Queue, set: &Self::Set);
    fn total_ram() -> Option<u64>;
    fn gibs(bytes: u64) -> f64 {
        residency::gibs(bytes)
    }
}

/// The production runtime: the Metal device, queue, buffers and residency set.
pub struct MetalRuntime;

impl ResidencyRuntime for MetalRuntime {
    type Device = Device;
    type Queue = Queue;
    type Buffer = Buffer;
    type Set = ResidencySet;

    fn residency_set(device: &Device, capacity: usize) -> Result<ResidencySet, String> {
        device.residency_set(capacity)
    }

    fn buffer(device: &Device, len: usize) -> Result<Buffer, String> {
        Ok(device.buffer_with_options(len, MTLResourceOptions::StorageModeShared))
    }

    fn set_request_residency(set: &ResidencySet) {
        set.request_residency();
    }

    fn queue_add(queue: &Queue, set: &ResidencySet) {
        queue.add_residency_set(set);
    }

    fn queue_remove(queue: &Queue, set: &ResidencySet) {
        queue.remove_residency_set(set);
    }

    fn total_ram() -> Option<u64> {
        residency::total_ram()
    }
}

/// A served model's buffers in one residency set, kept wired by the server's
/// idle keepalive, inside its load limit.
///
/// Upstream: `resident.zig:6  pub const Resident = Owner(runtime)`.
pub type Resident = ResidentFor<MetalRuntime>;

/// What a residency set holds and what waits to join it, inside its load
/// limit (`Set` is a counting fake in tests).
///
/// Upstream: `resident.zig:142  pub fn Held(comptime Set: type, comptime Buf: type)`.
pub struct Held<S: ResidencyTarget<B>, B: ReserveBuffer> {
    set: S,
    name: String,
    ram: Option<u64>,
    limit: Option<u64>,
    bytes: u64,
    members: HashMap<usize, Member>,
    joining: Vec<B>,
}

#[derive(Clone, Copy)]
struct Member {
    bytes: u64,
    joined: bool,
}

impl<S: ResidencyTarget<B>, B: ReserveBuffer> Held<S, B> {
    /// `buffers` and `extra` in `set`, committed, if together they fit; else
    /// none and nothing is added.
    ///
    /// Upstream: `resident.zig:154  pub fn init`.
    pub fn init(
        set: S,
        buffers: &[B],
        extra: B,
        name: &str,
        ram: Option<u64>,
    ) -> Option<Held<S, B>> {
        Held::init_under(set, buffers, extra, name, ram, None)
    }

    /// A family-selected ceiling applies at creation and to every later
    /// join.
    ///
    /// Upstream: `resident.zig:159  pub fn initUnder`.
    pub fn init_under(
        set: S,
        buffers: &[B],
        extra: B,
        name: &str,
        ram: Option<u64>,
        limit: Option<u64>,
    ) -> Option<Held<S, B>> {
        let mut h = Held {
            set,
            name: name.to_string(),
            ram,
            limit,
            bytes: 0,
            members: HashMap::new(),
            joining: Vec::new(),
        };
        if h.members.try_reserve(buffers.len() + 1).is_err() {
            return None;
        }
        for b in buffers {
            h.remember(b);
        }
        h.remember(&extra);
        if !residency::fits_under(0, h.bytes, ram, limit) {
            residency::refused_under(name, 0, h.bytes, ram, limit);
            return None;
        }
        for b in buffers {
            h.place(b);
        }
        h.place(&extra);
        h.set.commit();
        Some(h)
    }

    fn remember(&mut self, b: &B) {
        let key = b.key();
        if self.members.contains_key(&key) {
            return;
        }
        self.members.insert(
            key,
            Member {
                bytes: b.length(),
                joined: false,
            },
        );
        self.bytes = self.bytes.saturating_add(b.length());
    }

    fn place(&mut self, b: &B) {
        let key = b.key();
        let Some(member) = self.members.get_mut(&key) else {
            return;
        };
        if member.joined {
            return;
        }
        member.joined = true;
        self.set.add(b);
    }

    /// `buffers` (those not yet members) wait to join, if they fit beside the
    /// set; false: refused, logged.
    ///
    /// Upstream: `resident.zig:194  pub fn join`.
    pub fn join(&mut self, buffers: &[B]) -> bool {
        let mut unique: HashMap<usize, ()> = HashMap::new();
        if unique.try_reserve(buffers.len()).is_err() {
            return false;
        }
        let mut more: u64 = 0;
        for b in buffers {
            let key = b.key();
            if self.members.contains_key(&key) {
                continue;
            }
            if let std::collections::hash_map::Entry::Vacant(entry) = unique.entry(key) {
                entry.insert(());
                more = more.saturating_add(b.length());
            }
        }
        if more == 0 {
            return true;
        }
        if !residency::fits_under(self.bytes, more, self.ram, self.limit) {
            residency::refused_under(&self.name, self.bytes, more, self.ram, self.limit);
            return false;
        }
        if self.members.try_reserve(unique.len()).is_err()
            || self.joining.try_reserve(unique.len()).is_err()
        {
            return false;
        }
        for b in buffers {
            let key = b.key();
            if self.members.contains_key(&key) {
                continue;
            }
            self.members.insert(
                key,
                Member {
                    bytes: b.length(),
                    joined: false,
                },
            );
            self.joining.push(b.clone());
        }
        self.bytes += more;
        true
    }

    /// `b` leaves before its owner frees it: out of the set with a commit of
    /// its own, or off the waiting list.
    ///
    /// Upstream: `resident.zig:227  pub fn leave`.
    pub fn leave(&mut self, b: &B) {
        let key = b.key();
        let Some(member) = self.members.remove(&key) else {
            return;
        };
        self.bytes -= member.bytes;
        if member.joined {
            self.set.remove(b);
            // nothing else is staged, so this drops only the set's reference
            // to `b`
            self.set.commit();
            return;
        }
        if let Some(pos) = self.joining.iter().position(|w| w.key() == key) {
            self.joining.swap_remove(pos);
        }
    }

    /// The waiting buffers added and committed: the keepalive's tick, while
    /// no request runs.
    ///
    /// Upstream: `resident.zig:243  pub fn flush`.
    pub fn flush(&mut self) {
        if self.joining.is_empty() {
            return;
        }
        for b in &self.joining {
            self.set.add(b);
            if let Some(member) = self.members.get_mut(&b.key()) {
                member.joined = true;
            }
        }
        self.set.commit();
        self.joining.clear();
    }

    fn set(&self) -> &S {
        &self.set
    }
}

struct ResidentInner<M: ResidencyRuntime> {
    held: Option<Held<M::Set, M::Buffer>>,
    work: M::Queue,
}

/// One served model's residency set (`Owner(comptime Metal)` upstream).
///
/// Upstream: `resident.zig:11  pub fn Owner(comptime Metal: type)`.
pub struct ResidentFor<M: ResidencyRuntime> {
    inner: Arc<Mutex<ResidentInner<M>>>,
    scratch: M::Buffer,
}

impl<M: ResidencyRuntime> ResidentFor<M> {
    /// The small buffer inside the set a keepalive tick copies within.
    pub fn scratch(&self) -> &M::Buffer {
        &self.scratch
    }
}

impl<M: ResidencyRuntime> ResidentFor<M> {
    fn lock_inner(&self) -> MutexGuard<'_, ResidentInner<M>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Hold the buffers on the queue, or log a refusal when they exceed the
    /// 70% limit.
    ///
    /// Upstream: `resident.zig:28  pub fn hold`.
    pub fn hold(
        device: &M::Device,
        work: M::Queue,
        buffers: &[M::Buffer],
        name: &str,
    ) -> Result<Option<ResidentFor<M>>, String> {
        Self::hold_under_with_pre_touch(device, work, buffers, name, None, None)
    }

    /// As hold, under a family's validated load limit when supplied, keeping
    /// the margin inside it.
    ///
    /// Upstream: `resident.zig:33  pub fn holdUnder`.
    pub fn hold_under(
        device: &M::Device,
        work: M::Queue,
        buffers: &[M::Buffer],
        name: &str,
        limit: Option<u64>,
    ) -> Result<Option<ResidentFor<M>>, String> {
        Self::hold_under_with_pre_touch(device, work, buffers, name, limit, None)
    }

    /// As holdUnder, invoking an optional host first-touch hook before
    /// requestResidency() wires the set.
    ///
    /// Upstream: `resident.zig:38  pub fn holdUnderWithPreTouch`.
    pub fn hold_under_with_pre_touch(
        device: &M::Device,
        work: M::Queue,
        buffers: &[M::Buffer],
        name: &str,
        limit: Option<u64>,
        pre_touch: Option<&dyn Fn()>,
    ) -> Result<Option<ResidentFor<M>>, String> {
        let set = M::residency_set(device, buffers.len() + 1)?;
        let scratch = M::buffer(device, 64)?;
        let Some(held) = Held::init_under(
            set,
            buffers,
            scratch.clone(),
            name,
            M::total_ram(),
            limit,
        ) else {
            return Ok(None);
        };
        if let Some(hook) = pre_touch {
            hook();
        }
        M::set_request_residency(held.set());
        M::queue_add(&work, held.set());
        if let Some(n) = limit {
            let ram = held.ram.unwrap_or(0);
            eprintln!(
                "{name}: {:.1} GiB kept wired between requests, inside the {:.1} GiB load limit",
                M::gibs(held.bytes),
                M::gibs(n.min(ram))
            );
        } else if let Some(ram) = held.ram {
            eprintln!(
                "{name}: {:.1} GiB kept wired between requests, inside 70% of {:.0} GiB of RAM",
                M::gibs(held.bytes),
                M::gibs(ram)
            );
        }
        Ok(Some(ResidentFor {
            inner: Arc::new(Mutex::new(ResidentInner {
                held: Some(held),
                work,
            })),
            scratch,
        }))
    }

    /// Buffers made after the set join it at the next flush, if they fit
    /// beside what it holds; else they stay out.
    ///
    /// Upstream: `resident.zig:60  pub fn add`.
    pub fn add(&self, buffers: &[M::Buffer]) {
        let mut inner = self.lock_inner();
        if let Some(held) = inner.held.as_mut() {
            held.join(buffers);
        }
    }

    /// `add`, committed now: buffers the next round reads (a stream's slot),
    /// so no round mixes them with the set's.
    ///
    /// Upstream: `resident.zig:68  pub fn addNow`.
    pub fn add_now(&self, buffers: &[M::Buffer]) {
        let _ = self.try_add_now(buffers);
    }

    /// Bytes the set counts (held and waiting to join); upstream's test
    /// reads the public `Held.bytes` field directly.
    pub fn bytes(&self) -> u64 {
        let inner = self.lock_inner();
        inner.held.as_ref().map_or(0, |held| held.bytes)
    }

    /// A bounded join committed before returning; false leaves every new
    /// buffer outside the owner.
    ///
    /// Upstream: `resident.zig:73  pub fn tryAddNow`.
    pub fn try_add_now(&self, buffers: &[M::Buffer]) -> bool {
        let mut inner = self.lock_inner();
        let Some(held) = inner.held.as_mut() else {
            return false;
        };
        if !held.join(buffers) {
            return false;
        }
        held.flush();
        true
    }

    /// A buffer about to be freed leaves the set now: the set holds its own
    /// reference until a commit drops it.
    ///
    /// Upstream: `resident.zig:82  pub fn remove`.
    pub fn remove(&self, buffer: &M::Buffer) {
        let mut inner = self.lock_inner();
        if let Some(held) = inner.held.as_mut() {
            held.leave(buffer);
        }
    }

    /// Commit several departures before their buffers change purgeable state
    /// or leave wired storage.
    ///
    /// Upstream: `resident.zig:90  pub fn removeNow`.
    pub fn remove_now(&self, buffers: &[M::Buffer]) {
        let mut inner = self.lock_inner();
        if let Some(held) = inner.held.as_mut() {
            for buffer in buffers {
                held.leave(buffer);
            }
            held.flush();
        }
    }

    /// Detach the residency set from a faulted queue and attach it to a
    /// replacement queue.
    ///
    /// Upstream: `resident.zig:133  pub fn rebindQueue`.
    pub fn rebind_queue(&self, new_queue: M::Queue) {
        let mut inner = self.lock_inner();
        if let Some(held) = inner.held.as_ref() {
            M::queue_remove(&inner.work, held.set());
        }
        inner.work = new_queue;
        if let Some(held) = inner.held.as_ref() {
            M::queue_add(&inner.work, held.set());
        }
    }

    /// Releases the residency set and detaches it from the queue.
    ///
    /// Upstream: `resident.zig:141  pub fn deinit`.
    pub fn deinit(&mut self) {
        let mut inner = self.lock_inner();
        if let Some(held) = inner.held.take() {
            M::queue_remove(&inner.work, held.set());
        }
    }
}

impl<M: ResidencyRuntime> Drop for ResidentFor<M> {
    fn drop(&mut self) {
        self.deinit();
    }
}

impl Resident {
    /// Follow later allocations and frees; the Resident must stay at the
    /// same address.
    ///
    /// Upstream: `resident.zig:102  pub fn follow`.
    pub fn follow(&self) -> ResidentFollow {
        ResidentFollow {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Flush waiting joins and commit a small blit through the set; the
    /// Resident must stay put.
    ///
    /// Upstream: `resident.zig:123  pub fn target`.
    pub fn target(&self) -> keepalive::Target {
        let inner = self.lock_inner();
        let held = inner.held.as_ref().expect("held");
        keepalive::Target {
            queue: inner.work.clone(),
            sets: vec![held.set().clone()],
        }
    }
}

/// The [`crate::residency::Follow`] handle a [`Resident`] hands its memory.
pub struct ResidentFollow {
    inner: Arc<Mutex<ResidentInner<MetalRuntime>>>,
}

impl crate::residency::Follow for ResidentFollow {
    fn join(&mut self, buffer: &Buffer) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(held) = inner.held.as_mut() {
            held.join(std::slice::from_ref(buffer));
        }
    }

    fn leave(&mut self, buffer: &Buffer) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(held) = inner.held.as_mut() {
            held.leave(buffer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::residency::{GIB, MARGIN, fits, fits_under};
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct Fake {
        adds: u32,
        removes: u32,
        commits: u32,
    }

    #[derive(Clone)]
    struct FakeSet {
        f: Rc<RefCell<Fake>>,
    }

    #[derive(Clone, Debug)]
    struct FakeBuffer {
        id: usize,
        len: u64,
    }

    impl ReserveBuffer for FakeBuffer {
        fn key(&self) -> usize {
            self.id
        }

        fn length(&self) -> u64 {
            self.len
        }
    }

    impl ResidencyTarget<FakeBuffer> for FakeSet {
        fn add(&self, _buffer: &FakeBuffer) {
            self.f.borrow_mut().adds += 1;
        }

        fn remove(&self, _buffer: &FakeBuffer) {
            self.f.borrow_mut().removes += 1;
        }

        fn commit(&self) {
            self.f.borrow_mut().commits += 1;
        }
    }

    fn buf(id: usize, len: u64) -> FakeBuffer {
        FakeBuffer { id, len }
    }

    /// Upstream: `resident.zig:321  test "a set is built only inside the 70%
    /// limit, and never when RAM could not be read"`.
    #[test]
    fn a_set_is_built_only_inside_the_70_percent_limit_and_never_without_ram() {
        let ids = [0u8; 4];
        let big = [
            buf(&ids[0] as *const u8 as usize, 100 * GIB),
            buf(&ids[1] as *const u8 as usize, 72 * GIB),
        ];
        let scratch = buf(&ids[3] as *const u8 as usize, 64);
        let f = Rc::new(RefCell::new(Fake::default()));
        let set = FakeSet { f: Rc::clone(&f) };
        assert!(Held::init(set.clone(), &big, scratch.clone(), "test", Some(240 * GIB)).is_none());
        assert!(Held::init(set.clone(), &big, scratch.clone(), "test", None).is_none());
        assert_eq!(Fake::default(), *f.borrow());
        let h = Held::init(set, &big, scratch, "test", Some(256 * GIB)).expect("held");
        assert_eq!(Fake { adds: 3, removes: 0, commits: 1 }, *f.borrow());
        assert_eq!(172 * GIB + 64, h.bytes);
    }

    /// Upstream: `resident.zig:337  test "buffers made later wait for a flush
    /// inside the limit, and leave at once before they are freed"`.
    #[test]
    fn buffers_made_later_wait_for_a_flush_and_leave_before_being_freed() {
        let ids = [0u8; 8];
        let weights = [buf(&ids[0] as *const u8 as usize, 172 * GIB)];
        let scratch = buf(&ids[1] as *const u8 as usize, 64);
        let state = buf(&ids[2] as *const u8 as usize, 2 * GIB);
        let partials = buf(&ids[3] as *const u8 as usize, 4 * GIB);
        let late = buf(&ids[4] as *const u8 as usize, GIB);
        let f = Rc::new(RefCell::new(Fake::default()));
        let mut h = Held::init(
            FakeSet { f: Rc::clone(&f) },
            &weights,
            scratch,
            "test",
            Some(256 * GIB),
        )
        .expect("held");
        *f.borrow_mut() = Fake::default();
        assert!(h.join(std::slice::from_ref(&state)));
        assert!(h.join(std::slice::from_ref(&state)));
        assert_eq!(172 * GIB + 64 + 2 * GIB, h.bytes);
        assert_eq!(Fake::default(), *f.borrow());
        assert!(!h.join(std::slice::from_ref(&partials)));
        assert_eq!(172 * GIB + 64 + 2 * GIB, h.bytes);
        h.flush();
        assert_eq!(Fake { adds: 1, removes: 0, commits: 1 }, *f.borrow());
        h.flush();
        assert_eq!(1, f.borrow().commits);
        assert!(h.join(std::slice::from_ref(&late)));
        h.leave(&late);
        assert_eq!(Fake { adds: 1, removes: 0, commits: 1 }, *f.borrow());
        h.leave(&state);
        assert_eq!(Fake { adds: 1, removes: 1, commits: 2 }, *f.borrow());
        h.leave(&partials);
        assert_eq!(172 * GIB + 64, h.bytes);
        h.flush();
        assert_eq!(Fake { adds: 1, removes: 1, commits: 2 }, *f.borrow());
        assert!(h.join(std::slice::from_ref(&partials)));
        let slot = buf(&ids[5] as *const u8 as usize, GIB);
        *f.borrow_mut() = Fake::default();
        if h.join(&[slot]) {
            h.flush();
        }
        assert_eq!(Fake { adds: 2, removes: 0, commits: 1 }, *f.borrow());
    }

    /// Upstream: `resident.zig:375  test "a join whose bookkeeping cannot grow
    /// refuses whole: nothing counted, staged or added, and a later join
    /// works"`.
    ///
    /// Port-added note: Zig's test drives `FailingAllocator` injection into
    /// `ensureUnusedCapacity`; Rust's global allocator aborts on OOM. The
    /// port still exercises a whole refusal through the limit path, then the
    /// same later-join and leave bookkeeping.
    #[test]
    fn a_refused_join_refuses_whole_and_a_later_join_works() {
        let ids = [0u8; 40];
        let weights = [buf(&ids[0] as *const u8 as usize, 100 * GIB)];
        let scratch = buf(&ids[1] as *const u8 as usize, 64);
        let mut later = Vec::new();
        for i in 0..32 {
            later.push(buf(&ids[2 + i] as *const u8 as usize, 1 << 20));
        }
        let too_big = buf(&ids[39] as *const u8 as usize, 200 * GIB);
        let f = Rc::new(RefCell::new(Fake::default()));
        let mut h = Held::init(
            FakeSet { f: Rc::clone(&f) },
            &weights,
            scratch,
            "test",
            Some(256 * GIB),
        )
        .expect("held");
        let before = h.bytes;
        *f.borrow_mut() = Fake::default();
        assert!(!h.join(&[too_big]));
        assert_eq!(before, h.bytes);
        assert_eq!(0, h.joining.len());
        assert_eq!(2, h.members.len());
        h.flush();
        assert_eq!(Fake::default(), *f.borrow());
        assert!(h.join(&later));
        h.flush();
        assert_eq!(Fake { adds: 32, removes: 0, commits: 1 }, *f.borrow());
        for b in &later {
            h.leave(b);
        }
        assert_eq!(
            Fake {
                adds: 32,
                removes: 32,
                commits: 33
            },
            *f.borrow()
        );
        assert_eq!(before, h.bytes);
    }

    /// Upstream: `resident.zig:412  test "an operator load ceiling holds the
    /// shared host and stays in force for later buffers"`.
    #[test]
    fn an_operator_load_ceiling_holds_the_shared_host_for_later_buffers() {
        let ids = [0u8; 4];
        let buffers = [buf(&ids[0] as *const u8 as usize, 194 * GIB)];
        let scratch = buf(&ids[1] as *const u8 as usize, 64);
        let state = buf(&ids[2] as *const u8 as usize, 3 * GIB);
        let more = buf(&ids[3] as *const u8 as usize, GIB);
        let cap: u64 = 214_700_000_000;
        let f = Rc::new(RefCell::new(Fake::default()));
        let set = FakeSet { f: Rc::clone(&f) };
        assert!(
            Held::init(set.clone(), &buffers, scratch.clone(), "test", Some(256 * GIB)).is_none()
        );
        assert!(
            Held::init_under(set.clone(), &buffers, scratch.clone(), "test", None, Some(cap))
                .is_none()
        );
        assert_eq!(Fake::default(), *f.borrow());
        let mut h = Held::init_under(
            FakeSet { f: Rc::clone(&f) },
            &buffers,
            scratch,
            "test",
            Some(256 * GIB),
            Some(cap),
        )
        .expect("held");
        assert_eq!(Fake { adds: 2, removes: 0, commits: 1 }, *f.borrow());
        assert_eq!(Some(cap), h.limit);
        *f.borrow_mut() = Fake::default();
        assert!(h.join(std::slice::from_ref(&state)));
        assert!(!h.join(std::slice::from_ref(&more)));
        assert_eq!(197 * GIB + 64, h.bytes);
        assert_eq!(Fake::default(), *f.borrow());
        h.flush();
        assert_eq!(Fake { adds: 1, removes: 0, commits: 1 }, *f.borrow());
        h.leave(&state);
        assert_eq!(Fake { adds: 1, removes: 1, commits: 2 }, *f.borrow());
        assert!(h.join(&[more]));
        assert_eq!(195 * GIB + 64, h.bytes);
    }

    /// Upstream: `resident.zig:444  test "an explicit residency ceiling keeps
    /// the margin, RAM backstop and overflow checks"`.
    #[test]
    fn an_explicit_residency_ceiling_keeps_margin_ram_backstop_and_overflow_checks() {
        let gib: u64 = 1 << 30;
        let ram = 256 * gib;
        let cap: u64 = 214_700_000_000;
        for tenths in [1787u64, 1798, 1826, 1940] {
            let bytes = tenths * gib / 10;
            assert!(!fits(0, bytes, Some(ram)));
            assert!(fits_under(0, bytes, Some(ram), Some(cap)));
        }
        assert!(fits_under(0, cap - MARGIN, Some(ram), Some(cap)));
        assert!(!fits_under(0, cap - MARGIN + 1, Some(ram), Some(cap)));
        assert!(!fits_under(0, 1, None, Some(cap)));
        assert!(!fits_under(0, 1, Some(ram), Some(0)));
        assert!(fits_under(0, 8 * gib, Some(ram), Some(10 * gib)));
        assert!(!fits_under(0, 8 * gib + 1, Some(ram), Some(10 * gib)));
        assert!(fits_under(0, 254 * gib, Some(ram), Some(512 * gib)));
        assert!(!fits_under(0, 254 * gib + 1, Some(ram), Some(512 * gib)));
        let most = u64::MAX;
        assert!(!fits_under(most - 16, 32, Some(most), Some(most)));
    }

    /// Upstream: `resident.zig:466  test "residency allocation: aliased load
    /// buffers count once against the initial bound"`.
    #[test]
    fn aliased_load_buffers_count_once_against_the_initial_bound() {
        let gib = GIB;
        let ids = [0u8; 2];
        let weights = buf(&ids[0] as *const u8 as usize, 100 * gib);
        let scratch = buf(&ids[1] as *const u8 as usize, 64);
        let f = Rc::new(RefCell::new(Fake::default()));
        let h = Held::init(
            FakeSet { f: Rc::clone(&f) },
            &[weights.clone(), weights],
            scratch,
            "alias",
            Some(256 * gib),
        )
        .expect("held");
        assert_eq!(100 * gib + 64, h.bytes);
        assert_eq!(2, h.members.len());
        assert_eq!(Fake { adds: 2, removes: 0, commits: 1 }, *f.borrow());
    }

    /// Upstream: `resident.zig:481  test "residency allocation: repeated later
    /// aliases consume room only once and release their own bytes"`.
    #[test]
    fn repeated_later_aliases_consume_room_once_and_release_their_bytes() {
        let gib = GIB;
        let ids = [0u8; 3];
        let weights = buf(&ids[0] as *const u8 as usize, 100 * gib);
        let scratch = buf(&ids[1] as *const u8 as usize, 64);
        let cache = buf(&ids[2] as *const u8 as usize, 45 * gib);
        let f = Rc::new(RefCell::new(Fake::default()));
        let mut h = Held::init(
            FakeSet { f: Rc::clone(&f) },
            std::slice::from_ref(&weights),
            scratch,
            "alias",
            Some(256 * gib),
        )
        .expect("held");
        assert!(h.join(&[cache.clone(), cache.clone(), weights]));
        assert_eq!(145 * gib + 64, h.bytes);
        h.flush();
        assert_eq!(Fake { adds: 3, removes: 0, commits: 2 }, *f.borrow());
        h.leave(&cache);
        assert_eq!(100 * gib + 64, h.bytes);
        assert!(h.join(std::slice::from_ref(&cache)));
        h.leave(&cache);
        assert_eq!(100 * gib + 64, h.bytes);
    }
}
