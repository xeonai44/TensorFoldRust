# Performance measurements

This file records measured results, not targets. Every comparison must name the
workload, hardware, and whether it came from a microbenchmark or an end-to-end serve.

## 2026-12-06 — first optimization tranche

Environment: Apple Silicon (`arm64`), macOS 27.2.1, `rustc 1.96.0`, release/bench
profiles. Model: the pinned `Qwen3.5-2B-MLX-4bit` checkpoint. The pre-change serving
comparison used `python3 bench_compare.py`, two warmup replies and five timed
256-token greedy replies per engine.

### Serving baseline (before this tranche)

| Engine | Total decode throughput | Replies |
|---|---:|---|
| Zig | 48.8 tok/s | byte-identical to Rust |
| Rust | 47.6 tok/s | byte-identical to Zig |

### Sampling microbenchmarks

Criterion 0.7, full 248,320-token vocabulary row, 100 measurements. Before values
were saved with `--save-baseline before`.

| Case | Before | After | Result |
|---|---:|---:|---|
| `engine::choose`, greedy | 7.735 ms | 136.4 µs | −98.24%; no allocation or sort on greedy path |
| Qwen3.5 `draw`, greedy | 497.5 µs | 260.6 µs | about 47.6% faster; one vocabulary pass |
| Qwen3.5 sampled, `top_k=20` | 468.8 µs | 100.2 µs with reusable scratch | about 78.6% faster; zero steady-state allocations |
| Qwen3.5 sampled, full vocabulary | 11.579 ms | 11.847 ms with reusable scratch | not a win; sorting/libm dominates and remains follow-up work |

The full-vocabulary sampled case varied by several percent across runs. It must not be
reported as improved. The common `top_k=20` path and both greedy paths improved clearly.

### Other changes and their evidence

- FlashNext identity and pack-source checks now read only each safetensors header,
  not complete shard/pack payloads. A regression fixture with a 1 MiB tensor payload
  proves the returned read contains only the header while identity text matches the
  old whole-file implementation.
- FlashNext completed-round handling borrows one ring slot instead of allocating and
  decoding all 512 slots per completed round.
- Qwen27 greedy selection reads little-endian BF16 bytes directly; it no longer builds
  a vocabulary `Vec<u16>` per token.
- `Text` computes thinking-off/thinking-on generation-prompt token sequences once at
  model open. `reply_spans` no longer runs those four template/tokenizer probes per
  request.
- Streaming counts completion tokens without retaining a second full token history
  beside the SSE channel. Whole replies move their token/logprob vectors out of the
  finished mailbox instead of cloning them.
- `objc_getClass` now has the same `*const Class` declaration in both Metal modules,
  matching Apple and the locked `objc` crate.

### Post-change serving runs

The same serving comparison was run twice after the release build:

| Run | Zig | Rust | Reply equality |
|---|---:|---:|---|
| 1 | 50.7 tok/s | 46.7 tok/s | identical |
| 2 | 53.9 tok/s | 49.9 tok/s | identical |

Machine/run-to-run spread is too large to claim a consistent end-to-end serving win
from this tranche. The microbenchmark improvements above are direct measurements;
longer interleaved A/B serving runs are still needed for a small serving-level effect.

### Verification

The following completed with exit code 0 after the changes:

- `cargo check --workspace`
- `cargo test --workspace`
- `cargo build --release`
- `cargo test --release -p tensorfold-native --test serve_e2e -- --nocapture`
- `cargo test --release -p tensorfold-native --test golden -- --nocapture`

Strict all-target clippy reaches pre-existing failures in unrelated files under
`core`, `fabric`, `nemotron`, and the Qwen crates' older test modules. The Metal FFI
warning that previously stopped this gate is fixed; no lint issue was reported in the
new optimization code. The repository's pre-existing formatting drift is unchanged.

## 2026-12-06 — lane-round allocation tranche

Criterion 0.7, 100 measurements, fake backend, production logging disabled. The benchmark
includes engine/stream setup and 40 emitted tokens per stream, so these percentages are
not GPU serving claims.

| Case | Before | After | Change |
|---|---:|---:|---:|
| One stream, 40 tokens | 6.310 µs | 3.105 µs | −50.0% median |
| Two shared streams, 40 tokens each | 15.169 µs | 14.460 µs | −12.3% median |

Changes: direct `bumpalo` slice initialization removes temporary heap vectors, finished
stream cleanup no longer clones the live list, shared-round landing borrows it directly,
and log-only ID/value vectors are not constructed when `Engine.log` is `None`.
The warm single-stream allocation regression drops from 21 to 18 allocations per round.

Correctness evidence: `tensorfold-lanes --test allocation`, `tensorfold-lanes --test
engine`, and `cargo clippy -p tensorfold-lanes --all-targets -- -D warnings` pass.
`cargo test --workspace`, the release build, `serve_e2e`, and golden tests also pass.

The final `bench_compare.py` run measured **Rust 50.5 tok/s vs Zig 51.1 tok/s**, with
byte-identical greedy replies. `bench_compare.py` now points at the current
`/Volumes/llm/tensorfold/rust/target/release/tensorfold-native` binary.

## 2026-12-06 — Qwen27 cache and host bookkeeping

The Qwen27 attention hook now owns a reusable cache-handle vector. Its capacity is
reserved at runner construction and reused for every attention layer, instead of
allocating a new vector per layer. A Metal-backed regression proves the second fill
retains the same allocation. Other cache call sites and every Metal cache identity,
stride, and lifetime check remain unchanged.

Lane-host admission no longer constructs a proposer that is immediately discarded,
and decode-mark bookkeeping takes one lock instead of two. `tensorfold-lanes` passes
strict all-target clippy; Qwen27 passes strict library clippy and its library tests.
Full workspace and release gates are run for the combined tranche.

Full-vocabulary sampled optimization and Qwen state-copy/GPU-pipeline work remain open.

## 2026-12-06 — Qwen27 cache-handle reuse

The per-layer attention hook previously allocated a fresh `Vec<attn::Cache>` and cloned
all slot handles. `Runner` now owns a reusable cache vector with slot capacity; every
layer clears and refills it, preserving the same cache identities and checks.

Same-run Criterion comparison, eight handles, 100 measurements:

| Path | Time |
|---|---:|
| Previous `collect::<Vec<_>>()` | 107.68 ns |
| Reused vector | 92.10 ns |
| Reduction | **14.47%** |

This is a host-side microbenchmark, not an end-to-end throughput claim. The regression
test proves the vector pointer and capacity remain stable across fills. Qwen27's library
suite, production-library clippy, and real-checkpoint qualify gate pass.

The full workspace suite, release build, `serve_e2e`, and golden tests pass. The final
serving comparison measured **Rust 48.3 tok/s vs Zig 49.3 tok/s**, with byte-identical
greedy replies.

## 2026-12-07 — state-copy experiment and fabric CRC

Qwen3.5 state commit was compared against a single Metal blit command buffer containing
the same 36 copies. The resulting bytes matched, but host `memcpy` took **440.21 µs** and
Metal blit took **755.69 µs** for one row. Blit was therefore **not integrated**.

Fabric's bitwise CRC32 was replaced with `crc32fast` 1.5.2, using its standard
`Hasher::new()` wrapper so zlib output remains identical. Differential tests cover empty,
short, boundary-sized, and 64 KiB payloads. Same-run 1 MiB comparison:

| CRC implementation | Time |
|---|---:|
| Bitwise table construction and byte loop | 1.9079 ms |
| `crc32fast` runtime-selected implementation | 33.170 µs |

The accelerated implementation is selected for integration. Hex output for the prompt
SHA-256 now uses a nibble lookup instead of allocating a formatted string for every
digest byte.

The full workspace suite, release build, `serve_e2e`, and golden tests pass for this
tranche.

## 2026-12-07 — Qwen3.5 snapshot memory sizing

`Scratch::new` retains the upstream 32-row qualification contract. After qualification,
`Metal::new` now reallocates recurrence snapshots at
`clamp(streams * qualified_width, 1, 32)` rows when that bound is below 32. Prefill
scratch and logits keep their original capacities, and the default eight streams at
width 16 still use all 32 rows.

Each avoided snapshot row removes 18 MiB of recurrence storage across the 18 linear
layers. The regression test proves a reduced snapshot bound does not change prefill or
logits capacity. Qwen3.5 library tests, real-checkpoint qualify and lane gates, and
strict production-library clippy pass. The full workspace suite, release build,
`serve_e2e`, and golden tests also pass.

## 2026-12-07 — current Zig/Rust serving comparison

Fresh `bench_compare.py` run on `main` at `29346a62`, using the pinned Qwen3.5-2B
checkpoint, two warmups and five timed 256-token greedy replies per engine:

| Engine | Total time | Tokens | Throughput | Timed-run range |
|---|---:|---:|---:|---:|
| Zig | 23.08 s | 1,280 | **55.5 tok/s** | 55.4–55.5 tok/s |
| Rust | 23.20 s | 1,280 | **55.2 tok/s** | 55.0–55.3 tok/s |

Greedy replies were byte-identical. This run shows effective serving-throughput parity
on the tested workload; it does not guarantee parity on other models or prompt shapes.
