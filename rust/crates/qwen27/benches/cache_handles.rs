use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use tensorfold_metal::Gpu;
use tensorfold_qwen27::attention::{Cache, Ref};
use tensorfold_qwen27::decode_round::layer_caches_into;
use tensorfold_qwen27::round_plan::Round;

fn old_layer_caches(caches: &[Cache], slots: u32, layer: usize, round: &Round) -> Vec<Cache> {
    round
        .slots
        .iter()
        .map(|slot| caches[layer * slots as usize + *slot as usize].clone())
        .collect()
}

fn bench_cache_handles(c: &mut Criterion) {
    let gpu = Gpu::open().expect("the cache-handle benchmark requires a Metal device");
    let buffer = gpu.buffer_with_len(16);
    let caches: Vec<Cache> = (0..8)
        .map(|_| Cache {
            keys: Ref {
                buffer: buffer.clone(),
                offset: 0,
            },
            values: Ref {
                buffer: buffer.clone(),
                offset: 0,
            },
            capacity: 1,
            key_stride: 0,
            value_stride: 0,
            pages: None,
        })
        .collect();
    let round = Round {
        ids: Vec::new(),
        feed_positions: Vec::new(),
        draw_positions: Vec::new(),
        windows: Vec::new(),
        slots: (0..8).collect(),
        firsts: Vec::new(),
    };
    c.bench_function("eight cache handles old collect", |b| {
        b.iter(|| {
            black_box(old_layer_caches(
                black_box(&caches),
                1,
                0,
                black_box(&round),
            ))
        })
    });
    let mut scratch = Vec::with_capacity(8);
    c.bench_function("eight cache handles reused vector", |b| {
        b.iter(|| {
            layer_caches_into(
                black_box(&caches),
                1,
                0,
                black_box(&round),
                black_box(&mut scratch),
            );
            black_box(scratch.len())
        })
    });
}

criterion_group!(cache_handles, bench_cache_handles);
criterion_main!(cache_handles);
