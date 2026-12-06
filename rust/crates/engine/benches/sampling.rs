use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use tensorfold_engine::{Sampling, choose};

fn row(width: usize) -> (Vec<f64>, Vec<u64>) {
    let values: Vec<f64> = (0..width)
        .map(|i| ((i * 37 % 257) as f64 / 8.0) - 16.0)
        .collect();
    let ids: Vec<u64> = (0..width as u64).collect();
    (values, ids)
}

fn bench_choose(c: &mut Criterion) {
    let (values, ids) = row(248_320);
    c.bench_function("choose greedy full vocabulary", |b| {
        b.iter(|| {
            choose(
                black_box(&values),
                black_box(&ids),
                black_box(17),
                Sampling {
                    temperature: 0.0,
                    ..Sampling::default()
                },
            )
        })
    });
    c.bench_function("choose sampled top 20 full vocabulary", |b| {
        b.iter(|| {
            choose(
                black_box(&values),
                black_box(&ids),
                black_box(17),
                Sampling {
                    seed: 7,
                    top_k: 20,
                    top_p: 1.0,
                    ..Sampling::default()
                },
            )
        })
    });
    c.bench_function("choose sampled all full vocabulary", |b| {
        b.iter(|| {
            choose(
                black_box(&values),
                black_box(&ids),
                black_box(17),
                Sampling {
                    seed: 7,
                    top_k: 0,
                    top_p: 1.0,
                    ..Sampling::default()
                },
            )
        })
    });
}

criterion_group!(sampling, bench_choose);
criterion_main!(sampling);
