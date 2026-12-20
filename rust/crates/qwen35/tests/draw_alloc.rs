#![cfg(target_os = "macos")]
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use tensorfold_engine::Sampling;
use tensorfold_qwen35::backend::{DrawScratch, draw, draw_with_scratch};
use tensorfold_qwen35::config;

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
fn sampled_draws_reuse_preallocated_scratch() {
    let words: Vec<u16> = (0..config::VOCAB)
        .map(|i| ((((i * 37 % 257) as f32 / 8.0) - 16.0).to_bits() >> 16) as u16)
        .collect();
    let settings = [
        Sampling {
            seed: 7,
            top_k: 20,
            top_p: 0.95,
            ..Sampling::default()
        },
        Sampling {
            seed: 7,
            top_k: 0,
            top_p: 0.95,
            ..Sampling::default()
        },
    ];
    let mut scratch = DrawScratch::with_capacity(config::VOCAB);
    for (position, setting) in settings.into_iter().enumerate() {
        let position = position as u64;
        let first = draw_with_scratch(&words, Some(setting), position, &mut scratch);
        let (second, allocations) = count_allocations(|| {
            draw_with_scratch(&words, Some(setting), position + 2, &mut scratch)
        });
        assert_eq!(second, draw(&words, Some(setting), position + 2));
        assert_ne!(first, second);
        assert_eq!(allocations, 0, "sampled draw allocated with full scratch");
    }
}
