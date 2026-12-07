use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::sync::Arc;
use tensorfold_metal::Gpu;
use tensorfold_metal::sync::{CommandBuffer, OwnedBlit};
use tensorfold_qwen35::state::{CONV_BYTES, Cache, DELTA_BYTES, Mixer, Scratch};

fn blit_commit(cache: &mut Cache, scratch: &Scratch, gpu: &Gpu) {
    let command = CommandBuffer::from_queue(&gpu.queue());
    let blit = OwnedBlit::blit(command.clone());
    for (block, snapshot) in cache.blocks.iter().zip(&scratch.snapshots) {
        if let Mixer::Delta(delta) = block {
            let snapshot = snapshot.as_ref().expect("linear layers hold snapshots");
            blit.copy(&snapshot.recurrence, 0, &delta.recurrence, 0, DELTA_BYTES);
            blit.copy(&snapshot.conv, 0, &delta.conv, 0, CONV_BYTES);
        }
    }
    blit.end();
    command.commit();
    command.wait();
}

fn bytes_match(left: &Cache, right: &Cache) -> bool {
    left.blocks
        .iter()
        .zip(&right.blocks)
        .all(|(a, b)| match (a, b) {
            (Mixer::Delta(a), Mixer::Delta(b)) => {
                a.recurrence.host_bytes(0, DELTA_BYTES) == b.recurrence.host_bytes(0, DELTA_BYTES)
                    && a.conv.host_bytes(0, CONV_BYTES) == b.conv.host_bytes(0, CONV_BYTES)
            }
            _ => true,
        })
}

fn bench_state_commit(c: &mut Criterion) {
    let gpu = Arc::new(Gpu::open().expect("the state benchmark requires a Metal device"));
    let mut host_cache = Cache::new(gpu.clone(), 8192);
    let mut blit_cache = Cache::new(gpu.clone(), 8192);
    let scratch = Scratch::new(gpu.clone(), 32, 8192);

    c.bench_function("qwen35 one-row host memcpy commit", |b| {
        b.iter(|| host_cache.commit(black_box(&scratch), 0, 1, false))
    });
    c.bench_function("qwen35 one-row Metal blit commit", |b| {
        b.iter(|| blit_commit(black_box(&mut blit_cache), black_box(&scratch), &gpu))
    });

    host_cache.commit(&scratch, 0, 1, false);
    blit_commit(&mut blit_cache, &scratch, &gpu);
    assert!(bytes_match(&host_cache, &blit_cache));
}

criterion_group!(state_commit, bench_state_commit);
criterion_main!(state_commit);
