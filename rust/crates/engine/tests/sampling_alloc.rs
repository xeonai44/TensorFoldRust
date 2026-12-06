use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use tensorfold_engine::{ChooseScratch, Sampling, choose, choose_with_scratch};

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

#[test]
fn greedy_full_vocabulary_does_not_allocate() {
    let mut values: Vec<f64> = (0..248_320)
        .map(|i| ((i * 37 % 257) as f64 / 8.0) - 16.0)
        .collect();
    let ids: Vec<u64> = (0..248_320).collect();
    // Two equal maxima make the lowest-ID tie rule observable at both ends.
    values[35] = 100.0;
    values[50] = 100.0;
    let (result, allocations) = count_allocations(|| {
        choose(
            &values,
            &ids,
            17,
            Sampling {
                temperature: 0.0,
                ..Sampling::default()
            },
        )
    });
    assert_eq!(result, Ok(35));
    assert_eq!(
        allocations, 0,
        "greedy selection allocated {allocations} times"
    );
}

#[test]
fn sampled_choose_reuses_preallocated_scratch() {
    let values: Vec<f64> = (0..256).map(|i| (i as f64 * 0.5) - 64.0).collect();
    let ids: Vec<u64> = (0..256).collect();
    let settings = Sampling {
        seed: 1234,
        temperature: 0.7,
        top_p: 0.95,
        top_k: 0,
        min_p: 0.1,
    };
    let mut scratch = ChooseScratch::with_capacity(ids.len());
    let first = choose_with_scratch(&values, &ids, 17, settings, &mut scratch);
    let (second, allocations) =
        count_allocations(|| choose_with_scratch(&values, &ids, 18, settings, &mut scratch));
    assert_eq!(second, choose(&values, &ids, 18, settings));
    assert_ne!(first, second);
    assert_eq!(allocations, 0, "sampled scratch was not reused");
}
