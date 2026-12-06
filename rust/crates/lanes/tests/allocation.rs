use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::proposer::{Params, SuffixLookup};
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::FixedClock;

struct CountingAllocator;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ACTIVE.with(|active| {
            if active.get() {
                ALLOCATIONS.with(|count| count.set(count.get() + 1));
            }
        });
        // SAFETY: forwarding the caller's layout to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarding the original pointer and layout to the system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn count_allocations<T>(f: impl FnOnce() -> T) -> (T, usize) {
    ALLOCATIONS.with(|count| count.set(0));
    ACTIVE.with(|active| active.set(true));
    let result = f();
    ACTIVE.with(|active| active.set(false));
    (result, ALLOCATIONS.with(Cell::get))
}

fn model() -> Config {
    let costs: Vec<Cost> = (1..=16)
        .map(|w| Cost {
            width: w,
            ms: 5.0 + 0.8 * w as f64,
        })
        .collect();
    Config::new(
        &Model {
            exact_width: 16,
            gpu_tokens: true,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: 4,
            window_costs: &costs,
            mtp_step_ms: 0.5,
            hidden_rows: true,
            batch_rows: 32,
            max_streams: 8,
            draft_streams: true,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap()
}

#[test]
fn a_warm_single_stream_round_bounds_temporary_allocations() {
    let prompt = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
    let cfg = model();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut engine = Engine::init(&cfg, &mut target, &mut clock);
    let mut stream = Box::new(Stream::init(Spec {
        id: "s",
        prompt: &prompt,
        max_new: 40,
        eos: &[96],
        proposer: Some(Box::new(
            SuffixLookup::new(Params {
                min_match: 4,
                ..Params::default()
            })
            .unwrap(),
        )),
        think_close: &[90, 91, 92],
        think_end: 91,
        ..Spec::new("s", &prompt, 40)
    }));
    unsafe { engine.add_stream(&mut *stream) }.unwrap();
    engine.step().unwrap(); // warm the depth rule, proposer, and backend
    let (result, allocations) = count_allocations(|| engine.step());
    result.unwrap();
    assert!(
        allocations <= 18,
        "warm round regressed above the verified allocation bound: {allocations}"
    );
}
