use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use tensorfold_lanes::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::proposer::{Params, SuffixLookup};
use tensorfold_lanes::stream::{Spec, Stream};

const P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
const P2: [u32; 13] = [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9];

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

fn run(prompts: &[(&'static str, &'static [u32])]) -> Vec<Vec<u32>> {
    let cfg = model();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut engine = Engine::init(&cfg, &mut target, &mut clock);
    let mut streams: Vec<Box<Stream<'_>>> = Vec::with_capacity(prompts.len());
    for (id, prompt) in prompts {
        streams.push(Box::new(Stream::init(Spec {
            id,
            prompt,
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
            ..Spec::new(id, prompt, 40)
        })));
    }
    for stream in streams.iter_mut() {
        unsafe { engine.add_stream(&mut **stream) }.unwrap();
    }
    while engine.active_count() > 0 {
        engine.step().unwrap();
    }
    streams.iter().map(|s| s.emitted().to_vec()).collect()
}

fn bench_rounds(c: &mut Criterion) {
    c.bench_function("one stream 40 tokens", |b| {
        b.iter(|| black_box(run(&[("s", &P1)])))
    });
    c.bench_function("two shared streams 40 tokens each", |b| {
        b.iter(|| black_box(run(&[("a", &P1), ("b", &P2)])))
    });
}

criterion_group!(rounds, bench_rounds);
criterion_main!(rounds);
