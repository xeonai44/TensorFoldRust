use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn bitwise_crc32(bytes: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, entry) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *entry = c;
    }
    let mut crc = 0xffff_ffffu32;
    for &byte in bytes {
        crc = table[((crc ^ byte as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    crc ^ 0xffff_ffff
}

fn accelerated_crc32(bytes: &[u8]) -> u32 {
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(bytes);
    hasher.finalize()
}

fn bench_crc(c: &mut Criterion) {
    let payload: Vec<u8> = (0..1_048_576).map(|i| (i * 37 % 251) as u8).collect();
    assert_eq!(bitwise_crc32(&payload), accelerated_crc32(&payload));
    c.bench_function("1 MiB bitwise table CRC32", |b| {
        b.iter(|| bitwise_crc32(black_box(&payload)))
    });
    c.bench_function("1 MiB accelerated CRC32", |b| {
        b.iter(|| accelerated_crc32(black_box(&payload)))
    });
}

criterion_group!(crc, bench_crc);
criterion_main!(crc);
