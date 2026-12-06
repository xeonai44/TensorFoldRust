use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use tensorfold_engine::Sampling;
use tensorfold_qwen35::backend::{DrawScratch, draw, draw_with_scratch};
use tensorfold_qwen35::config;

fn words() -> Vec<u16> {
    (0..config::VOCAB)
        .map(|i| {
            let x = ((i * 37 % 257) as f32 / 8.0) - 16.0;
            (x.to_bits() >> 16) as u16
        })
        .collect()
}

fn bench_draw(c: &mut Criterion) {
    let words = words();
    c.bench_function("qwen35 greedy draw", |b| {
        b.iter(|| draw(black_box(&words), None, black_box(17)))
    });
    c.bench_function("qwen35 sampled top 20 draw", |b| {
        b.iter(|| {
            draw(
                black_box(&words),
                Some(Sampling {
                    seed: 7,
                    top_k: 20,
                    top_p: 1.0,
                    ..Sampling::default()
                }),
                black_box(17),
            )
        })
    });
    c.bench_function("qwen35 sampled all draw", |b| {
        b.iter(|| {
            draw(
                black_box(&words),
                Some(Sampling {
                    seed: 7,
                    top_k: 0,
                    top_p: 1.0,
                    ..Sampling::default()
                }),
                black_box(17),
            )
        })
    });
    let mut scratch = DrawScratch::with_capacity(config::VOCAB);
    c.bench_function("qwen35 sampled top 20 reusable scratch", |b| {
        b.iter(|| {
            draw_with_scratch(
                black_box(&words),
                Some(Sampling {
                    seed: 7,
                    top_k: 20,
                    top_p: 1.0,
                    ..Sampling::default()
                }),
                black_box(17),
                black_box(&mut scratch),
            )
        })
    });
    c.bench_function("qwen35 sampled all reusable scratch", |b| {
        b.iter(|| {
            draw_with_scratch(
                black_box(&words),
                Some(Sampling {
                    seed: 7,
                    top_k: 0,
                    top_p: 1.0,
                    ..Sampling::default()
                }),
                black_box(17),
                black_box(&mut scratch),
            )
        })
    });
}

criterion_group!(draws, bench_draw);
criterion_main!(draws);
