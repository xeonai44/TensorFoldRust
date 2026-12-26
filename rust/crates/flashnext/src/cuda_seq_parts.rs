//! A contiguous sequence whose conv windows, states and tail are views of one
//! reused block (`cuda_lane_parts.zig`).
//!
//! Port of `zig/src/families/flashnext/cuda_seq_parts.zig` (71 lines) and its
//! 9-test suite `cuda_seq_parts_test.zig` over the safe device seam. Device
//! page pools and the live lane opener stay device-bound.

use crate::cuda_carve::{CarveError, Carved, Plan};
use crate::cuda_heads::Heads;
use crate::cuda_host::{DeviceBuf, DeviceError};
use crate::cuda_pages::PageError;
use crate::cuda_prompt::{zeros, Engine, RoundGraph, Seq, Stream, LOGITS_BYTES};
use crate::cuda_prompt_wt::{
    ATTN_N, LINEAR_N, PLE_TAIL_N, VOCAB, WIDE, WINDOW,
};
use crate::cuda_seq_bytes::{self as sizes, seq_bytes_paged};

/// A sequence's fixed-size buffers in one block (`newSeqIn`) at heads `h`.
///
/// Upstream: `cuda_seq_parts.zig:14  pub fn seqPartsBytes`.
#[must_use]
pub fn seq_parts_bytes(h: Heads) -> usize {
    LINEAR_N * sizes::conv_bytes(h).div_ceil(256) * 256
        + LINEAR_N * sizes::state_bytes(h).div_ceil(256) * 256
        + (PLE_TAIL_N * WIDE * 2).div_ceil(256) * 256
}

/// `n` borrowed views of `len` bytes from `p` on, 256-byte aligned.
///
/// Upstream: `cuda_seq_parts.zig:20  fn viewsAt`.
fn views_at(p: &mut u64, n: usize, len: usize) -> Vec<DeviceBuf> {
    (0..n).map(|_| view_at(p, len)).collect()
}

/// One borrowed view of `len` bytes from `p`, advancing 256-aligned.
///
/// Upstream: `cuda_seq_parts.zig:26  fn viewAt`.
fn view_at(p: &mut u64, len: usize) -> DeviceBuf {
    let b = DeviceBuf {
        ptr: *p,
        len,
        borrowed: true,
    };
    *p += (len.div_ceil(256) * 256) as u64;
    b
}

/// The errors `new_seq_in` can return.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqPartsError {
    UnexpectedTensor,
    Page(PageError),
    Device(DeviceError),
    /// The `cuda_prompt`/`cuda_carve` host seam's refusal.
    Carve(CarveError),
}

impl std::fmt::Display for SeqPartsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SeqPartsError::UnexpectedTensor => f.write_str("UnexpectedTensor"),
            SeqPartsError::Page(e) => e.fmt(f),
            SeqPartsError::Device(e) => e.fmt(f),
            SeqPartsError::Carve(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SeqPartsError {}

impl From<PageError> for SeqPartsError {
    fn from(e: PageError) -> SeqPartsError {
        SeqPartsError::Page(e)
    }
}

impl From<DeviceError> for SeqPartsError {
    fn from(e: DeviceError) -> SeqPartsError {
        SeqPartsError::Device(e)
    }
}

fn fill_seq<'a>(
    engine: &Engine<'a>,
    seq: &mut Seq<'a>,
    cap: usize,
    block: DeviceBuf,
) -> Result<(), SeqPartsError> {
    let parts = seq_parts_bytes(engine.heads);
    engine.round_graph.clear();
    seq.logits = vec![0u8; LOGITS_BYTES];
    engine.driver.fill8(block.ptr, parts, 0)?;
    let mut at = block.ptr;
    seq.conv = views_at(&mut at, LINEAR_N, sizes::conv_bytes(engine.heads));
    seq.state = views_at(&mut at, LINEAR_N, sizes::state_bytes(engine.heads));
    seq.tail = view_at(&mut at, PLE_TAIL_N * WIDE * 2);
    // TF_CUDA_CARVEOUT: the planes the load plan counts into the room are
    // claimed here, as newSeqOn does.
    if let Some(c) = engine.carve {
        c.take(&mut seq.carved, cap)?;
    }
    seq.kc = zeros(
        engine.driver,
        ATTN_N,
        sizes::kv_bytes(cap, engine.heads),
        seq.carved.of(crate::cuda_pages::Part::Key),
    )?;
    seq.vc = zeros(
        engine.driver,
        ATTN_N,
        sizes::kv_bytes(cap, engine.heads),
        seq.carved.of(crate::cuda_pages::Part::Value),
    )?;
    seq.ikc = zeros(
        engine.driver,
        ATTN_N,
        sizes::index_bytes(cap),
        seq.carved.of(crate::cuda_pages::Part::Index),
    )?;
    seq.pooled = zeros(
        engine.driver,
        ATTN_N,
        sizes::pooled_bytes(cap),
        seq.carved.of(crate::cuda_pages::Part::Pooled),
    )?;
    Ok(())
}

/// A contiguous sequence whose conv windows, states and tail are views of
/// `block` (zeroed here); its caches its own.
///
/// Upstream: `cuda_seq_parts.zig:34  pub fn newSeqIn`.
///
/// # Errors
/// `UnexpectedTensor` for a short block or bad cap, or any page/device
/// refusal from the allocation plan.
pub fn new_seq_in<'a>(
    engine: &Engine<'a>,
    cap: usize,
    block: DeviceBuf,
) -> Result<Seq<'a>, SeqPartsError> {
    if block.len < seq_parts_bytes(engine.heads) {
        return Err(SeqPartsError::UnexpectedTensor);
    }
    engine.round_graph.clear();
    if cap == 0 || cap > WINDOW {
        return Err(SeqPartsError::UnexpectedTensor);
    }
    seq_bytes_paged(cap, 0, engine.heads)?;
    let mut seq = Seq {
        driver: engine.driver,
        generation: 0,
        heads: engine.heads,
        conv: Vec::new(),
        state: Vec::new(),
        kc: Vec::new(),
        vc: Vec::new(),
        ikc: Vec::new(),
        pooled: Vec::new(),
        carved: Carved::default(),
        tail: DeviceBuf::default(),
        history: [engine.eos, engine.eos],
        fed: 0,
        logits: Vec::new(),
        cap,
    };
    if let Err(e) = fill_seq(engine, &mut seq, cap, block) {
        seq.deinit();
        return Err(e);
    }
    Ok(seq)
}

const _: () = {
    assert!(VOCAB == 248_320);
    let _ = Stream;
    let _ = RoundGraph;
    let _ = Plan::of;
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_carve::{self as carve, Carveout, Settings, Spans};
    use crate::cuda_pages::Part;
    use crate::cuda_host::Device;
    use crate::cuda_prompt_wt;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct MockState {
        next: u64,
        allocations: usize,
        failures: usize,
        owned: Option<u64>,
        owned_frees: usize,
        borrowed_frees: usize,
        live_at_failure: usize,
        free_at_failure: usize,
        budget_left: Option<usize>,
        carve: Option<(Rc<RefCell<Spans>>, usize, u64)>,
        fills: usize,
    }

    #[derive(Clone)]
    struct MockDevice {
        st: Rc<RefCell<MockState>>,
    }

    impl MockDevice {
        fn new() -> MockDevice {
            MockDevice {
                st: Rc::new(RefCell::new(MockState {
                    next: 0x100_000,
                    allocations: 0,
                    failures: 0,
                    owned: None,
                    owned_frees: 0,
                    borrowed_frees: 0,
                    live_at_failure: 0,
                    free_at_failure: 0,
                    budget_left: None,
                    carve: None,
                    fills: 0,
                })),
            }
        }
        fn set_budget(&self, left: usize, carve: &Carveout<'_>) {
            let mut s = self.st.borrow_mut();
            s.budget_left = Some(left);
            s.carve = Some((Rc::clone(&carve.spans), carve.bytes(), carve.dev));
        }
        fn clear_budget(&self) {
            let mut s = self.st.borrow_mut();
            s.budget_left = None;
        }
    }

    impl Device for MockDevice {
        fn alloc(&self, len: usize) -> Result<DeviceBuf, DeviceError> {
            let mut s = self.st.borrow_mut();
            if let Some(left) = s.budget_left {
                if left == 0 {
                    s.failures += 1;
                    if let Some((spans, _total, _)) = s.carve.clone() {
                        let (n, free) = {
                            let sp = spans.borrow();
                            (sp.n(), sp.free())
                        };
                        s.live_at_failure = n;
                        s.free_at_failure = free;
                    }
                    return Err(DeviceError::NotReady);
                }
                s.budget_left = Some(left - 1);
                s.allocations += 1;
            }
            let ptr = s.next;
            s.next += len as u64 + 256;
            if s.budget_left.is_some() {
                s.owned = Some(ptr);
            }
            Ok(DeviceBuf {
                ptr,
                len,
                borrowed: false,
            })
        }
        fn free(&self, buf: &mut DeviceBuf) {
            let mut s = self.st.borrow_mut();
            if s.owned == Some(buf.ptr) {
                s.owned_frees += 1;
            }
            if let Some((_, total, dev)) = s.carve.as_ref() {
                if buf.ptr >= *dev && buf.ptr - *dev < *total as u64 {
                    s.borrowed_frees += 1;
                }
            }
            buf.ptr = 0;
        }
        fn fill8(&self, _ptr: u64, _len: usize, _value: u8) -> Result<(), DeviceError> {
            self.st.borrow_mut().fills += 1;
            Ok(())
        }
        fn sync(&self) -> Result<(), DeviceError> {
            Ok(())
        }
    }

    /// Mirrors `cuda_seq_parts_test.zig:14  test "a lane stream's cache from a reused parts block takes the carveout's first planes"`.
    #[test]
    fn a_lane_streams_cache_from_a_reused_parts_block_takes_the_carveouts_first_planes() {
        let d = MockDevice::new();
        let stream = Stream;
        let carve = Carveout::new(&d, 256 << 20, 0x70_0000_0000);
        let window = 2048usize;
        let plan = Plan::of(&carve, window, Heads::FULL);
        assert!(plan.n[0] > 0);
        let mut engine = Engine::new(&d, &stream, Heads::FULL);
        engine.eos = 7;
        engine.chunk = 16;
        engine.carve = Some(plan);
        let mut block = d
            .alloc(seq_parts_bytes(engine.heads))
            .unwrap();
        let mut seq = new_seq_in(&engine, 512, block).unwrap();
        assert!(seq.carved.carve.is_some());
        assert_eq!(plan.n[0], seq.carved.of(Part::Key).len());
        assert_eq!(plan.n[1], seq.carved.of(Part::Value).len());
        assert_eq!(plan.n[2], seq.carved.of(Part::Index).len());
        assert_eq!(plan.n[3], seq.carved.of(Part::Pooled).len());
        assert!(seq.kc[0].borrowed && seq.kc[0].ptr == carve.dev);
        assert!(carve.free_bytes() < carve.bytes());

        let mut seq2 = new_seq_in(&engine, 512, block).unwrap();
        assert!(seq2.carved.carve.is_none());
        assert!(!seq2.kc[0].borrowed);
        seq2.deinit();
        seq.deinit();
        d.free(&mut block);
    }

    /// Mirrors `cuda_seq_parts_test.zig:52  test "newSeqIn with no carve plan: no carved planes, every buffer its own"`.
    #[test]
    fn newseqin_with_no_carve_plan_no_carved_planes_every_buffer_its_own() {
        let d = MockDevice::new();
        let stream = Stream;
        let mut engine = Engine::new(&d, &stream, Heads::FULL);
        engine.eos = 7;
        engine.chunk = 16;
        engine.carve = None;
        let block = d.alloc(seq_parts_bytes(engine.heads)).unwrap();
        let mut seq = new_seq_in(&engine, 512, block).unwrap();
        assert!(seq.carved.carve.is_none());
        assert!(!seq.kc[0].borrowed);
        seq.deinit();
    }

    /// Mirrors `cuda_seq_parts_test.zig:68  test "carveout.open refuses tp 2 before it touches the context"`.
    #[test]
    fn carveout_open_refuses_tp_2_before_it_touches_the_context() {
        assert_eq!(
            Err(CarveError::FlashNextCarveoutUnsupported),
            carve::open_with(Settings { flag: false, on: Some("1"), mib: Some("64") }, 2)
        );
        assert_eq!(
            Ok(None),
            carve::open_with(Settings { flag: false, on: Some("0"), mib: Some("64") }, 2)
        );
        assert_eq!(
            Err(CarveError::InvalidEnvironment),
            carve::open_with(Settings { flag: false, on: Some("yes"), mib: None }, 1)
        );
    }

    /// Mirrors `cuda_seq_parts_test.zig:77  test "the open path opens the carveout before the glue, the engine or any weight loads"`.
    #[test]
    fn the_open_path_opens_the_carveout_before_the_glue_the_engine_or_any_weight_loads() {
        let source =
            include_str!("../../../../zig/src/families/flashnext/cuda_lanes_load.zig");
        let entry = source.find("pub fn open(").expect("open");
        let opened = source[entry..]
            .find("carve.open(gpa, ctx, o.tp)")
            .map(|i| entry + i)
            .expect("carve.open");
        for call in [
            "Glue.load(",
            "F.comparison(",
            "ranks.Session.init(",
            "Engine.initRank(",
            "dropPageCache(",
            "load_cache.finish",
        ] {
            let at = source[entry..].find(call).map(|i| entry + i).expect(call);
            assert!(opened < at, "{call}");
        }
        assert!(source[opened + 1..].find("carve.open(").is_none());
    }

    fn carveout(d: &MockDevice, size: usize) -> Carveout<'_> {
        Carveout::new(d, size, 0x70_0000_0000)
    }

    /// Mirrors `cuda_seq_parts_test.zig:100  test "carved planes: a failed buffer after take returns the planes and frees the owned buffer once"`.
    #[test]
    fn carved_planes_a_failed_buffer_after_take_returns_the_planes_and_frees_the_owned_buffer_once()
    {
        let d = MockDevice::new();
        let stream = Stream;
        let room = carve::plane_bytes(Part::Key, 2048, Heads::FULL)
            + carve::plane_bytes(Part::Value, 2048, Heads::FULL);
        let carve = carveout(&d, room);
        let plan = Plan::of(&carve, 2048, Heads::FULL);
        assert_eq!([1, 1, 0, 0], plan.n);
        let mut engine = Engine::new(&d, &stream, Heads::FULL);
        engine.eos = 7;
        engine.chunk = 16;
        engine.carve = Some(plan);
        let block = d.alloc(seq_parts_bytes(engine.heads)).unwrap();

        d.set_budget(1, &carve);
        assert!(matches!(
            new_seq_in(&engine, 512, block),
            Err(SeqPartsError::Device(DeviceError::NotReady))
        ));
        d.clear_budget();
        let observed = d.st.borrow();
        assert_eq!(1, observed.allocations);
        assert_eq!(1, observed.failures);
        assert_eq!(2, observed.live_at_failure);
        assert!(observed.free_at_failure < carve.bytes());
        assert_eq!(1, observed.owned_frees);
        assert_eq!(0, observed.borrowed_frees);
        drop(observed);
        assert_eq!(0, carve.spans.borrow().n());
        assert_eq!(carve.bytes(), carve.free_bytes());
        let mut owner = Carved::default();
        plan.take(&mut owner, 512).unwrap();
        assert_eq!(2, carve.spans.borrow().n());
        owner.give();
        assert_eq!(carve.bytes(), carve.free_bytes());
    }

    /// Mirrors `cuda_seq_parts_test.zig:132  test "carved planes: the last fallible load precedes transfer to the engine's sole closer"`.
    #[test]
    fn carved_planes_the_last_fallible_load_precedes_transfer_to_the_engines_sole_closer() {
        let load =
            include_str!("../../../../zig/src/families/flashnext/cuda_lanes_load.zig");
        let start = load.find("pub fn open(").expect("open");
        let end = load[start..]
            .find("\n}\n")
            .map(|i| start + i)
            .expect("end");
        let body = &load[start..end];
        let opened = body.find("carve.open(gpa, ctx, o.tp)").expect("opened");
        let guard = "errdefer if (carveout) |c| carve.close(gpa, c);";
        let guarded = body.find(guard).expect("guard");
        let transfer = "own.engine.carve = plan;";
        let assigned = body.find(transfer).expect("transfer");
        let last_try = body.rfind("try ").expect("try");
        assert!(opened < guarded && guarded < assigned && last_try < assigned);
        assert_eq!(1, body.matches(guard).count());
        assert_eq!(1, body.matches(transfer).count());
        assert_eq!(1, body.matches("carve.close(").count());
        let engine =
            include_str!("../../../../zig/src/families/flashnext/cuda_prompt.zig");
        assert_eq!(1, engine.matches("carveout.close(e.gpa, p.carve)").count());
        assert_eq!(1, engine.matches("s.carved.give();").count());
        let lanes =
            include_str!("../../../../zig/src/families/flashnext/cuda_lanes.zig");
        let release = lanes
            .find("pub fn release(p: *anyopaque)")
            .expect("release");
        let released = lanes[release..]
            .find("\n        }")
            .map(|i| release + i)
            .expect("end release");
        let cleanup = &lanes[release..released];
        assert_eq!(1, cleanup.matches("own.engine.deinit();").count());
        assert_eq!(0, cleanup.matches("carve.close(").count());
        assert_eq!(0, cleanup.matches("carveout.close(").count());
    }

    /// Mirrors `cuda_seq_parts_test.zig:165  test "carved planes: a carveout another cache holds hands out none"`.
    #[test]
    fn carved_planes_a_carveout_another_cache_holds_hands_out_none() {
        let d = MockDevice::new();
        let carve = carveout(&d, 64 << 20);
        let plan = Plan::of(&carve, 2048, Heads::FULL);
        let mut first = Carved::default();
        plan.take(&mut first, 512).unwrap();
        assert!(first.carve.is_some() && !first.of(Part::Key).is_empty());
        let held = carve.free_bytes();
        let mut second = Carved::default();
        plan.take(&mut second, 512).unwrap();
        assert!(second.carve.is_none() && second.of(Part::Key).is_empty());
        assert_eq!(held, carve.free_bytes());
        first.give();
        assert_eq!(carve.bytes(), carve.free_bytes());
    }

    /// Mirrors `cuda_seq_parts_test.zig:181  test "carved planes: a value plane that does not fit gives its key back; the planes taken free the whole carveout"`.
    #[test]
    fn carved_planes_a_value_plane_that_does_not_fit_gives_its_key_back() {
        let d = MockDevice::new();
        let key = carve::plane_bytes(Part::Key, 512, Heads::FULL).div_ceil(256) * 256;
        let value = carve::plane_bytes(Part::Value, 512, Heads::FULL).div_ceil(256) * 256;
        let room = 2 * key + value;
        let carve = carveout(&d, room);
        let plan: Plan<'_> = Plan {
            carve: &carve,
            n: [2, 2, 0, 0],
            heads: Heads::FULL,
        };
        let mut into = Carved::default();
        plan.take(&mut into, 512).unwrap();
        assert!(into.of(Part::Key).len() == 1 && into.of(Part::Value).len() == 1);
        assert_eq!(room - key - value, carve.free_bytes());
        into.give();
        assert_eq!(carve.bytes(), carve.free_bytes());
    }

    /// Mirrors `cuda_seq_parts_test.zig:200  test "carved planes: the owner gives them back once; a second give changes nothing"`.
    #[test]
    fn carved_planes_the_owner_gives_them_back_once_a_second_give_changes_nothing() {
        let d = MockDevice::new();
        let carve = carveout(&d, 64 << 20);
        let plan = Plan::of(&carve, 2048, Heads::FULL);
        let mut owner = Carved::default();
        plan.take(&mut owner, 512).unwrap();
        owner.give();
        assert!(owner.carve.is_none() && owner.of(Part::Key).is_empty());
        let mut next_owner = Carved::default();
        plan.take(&mut next_owner, 512).unwrap();
        let held = carve.free_bytes();
        assert!(held < carve.bytes());
        owner.give();
        assert_eq!(held, carve.free_bytes());
        next_owner.give();
        assert_eq!(carve.bytes(), carve.free_bytes());
    }

    /// Port-added: `seq_parts_bytes` is 256-aligned per buffer, and a short
    /// block or invalid cap is refused.
    #[test]
    fn port_added_seq_parts_bytes_and_cap_refusal() {
        let h = Heads::FULL;
        let expect = cuda_prompt_wt::LINEAR_N
            * sizes::conv_bytes(h).div_ceil(256)
            * 256
            + cuda_prompt_wt::LINEAR_N * sizes::state_bytes(h).div_ceil(256) * 256
            + (cuda_prompt_wt::PLE_TAIL_N * cuda_prompt_wt::WIDE * 2)
                .div_ceil(256)
                * 256;
        assert_eq!(expect, seq_parts_bytes(h));
        let d = MockDevice::new();
        let stream = Stream;
        let engine = Engine::new(&d, &stream, h);
        let short = DeviceBuf {
            ptr: 0x1000,
            len: seq_parts_bytes(h) - 1,
            borrowed: true,
        };
        assert!(matches!(
            new_seq_in(&engine, 16, short),
            Err(SeqPartsError::UnexpectedTensor)
        ));
        let block = d.alloc(seq_parts_bytes(h)).unwrap();
        assert!(matches!(
            new_seq_in(&engine, 0, block),
            Err(SeqPartsError::UnexpectedTensor)
        ));
        assert!(matches!(
            new_seq_in(&engine, cuda_prompt_wt::WINDOW + 1, block),
            Err(SeqPartsError::UnexpectedTensor)
        ));
    }
}
