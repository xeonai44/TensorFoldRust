## Current upstream sync status (2026-12-07)

- Baseline: upstream `615568289`, tracked by GitHub issue #1.
- FlashNext bare-text metadata admission, Qwen4-35B geometry, per-head n-gram tables, FSR refusals, and synthetic bare-text pack construction are ported and workspace-green.
- FlashNext `load_weights.zig` metadata inventory and per-open seen-name scoping are ported with upstream's arithmetic, width, expert, bare-text, and reopen tests; TFQ3 sidecar accounting remains open.
- Uniform and mixed-width 4-bit packs are ported: exact widening preserves dequantized values across 126 source/target combinations, and mixed members fuse at their common width before decode/MLX output.
- FlashNext direct-read `engine_widths.zig` is ported with expert, embedding, PLE, uniform-detection, and Qwen4 16-table tests; Metal apply/warmup remains open.
- Nested shard paths are supported through production checkpoint loading with portable component validation; traversal and unsafe names refuse before path joining.
- `pack_raw.zig` now validates every raw expert, embedding, and PLE affine triple before pack allocation; mismatched headers refuse without output files.
- FlashNext metadata admission now returns the validated direct-read width set for the later Metal runtime; Qwen4 4/64 and uniform 125B fixtures both pass.
- Core `tfq3_format.zig` and shared range arithmetic are ported with bounded little-endian reads.
- FlashNext TFQ3 shard/table validation, checked sidecar scanning, and routed-byte inventory accounting are ported; GPU execution remains open.
- Real 35B weight-resident engine/serving parity remains open; do not treat the historical notes below as evidence those gates ran.

## Objective
- Port TensorFold (Zig LLM inference engine for Metal/CUDA at `/Volumes/llm/tensorfold`) to Rust at `/Volumes/llm/tensorfoldrust` with byte-exact parity, following `docs/PORTING-PLAN.md`, documenting and testing every tranche on both the Mac and the Ubuntu box
- Progress: FlashNext, qwen27 (incl. the whole DFlash2 runtime + host glue), GLM, kimi_k3 families complete as upstream's files; Nemotron Metal family in progress (config/weights/state done, encoder mid-flight); remaining: nemotron kernels/forward/round machinery, qwen27 serve wiring + golden gate, flashnext big-Mac gates

## Important Details
- Upstream Zig: `/Volumes/llm/tensorfold`; Rust port: `/Volumes/llm/tensorfoldrust` (**no commits ever** — 646 files staged via `git add -A`; always `cd /Volumes/llm/tensorfoldrust && …` or pass `workdir` — the shell drifts)
- **Ubuntu box**: 192.168.1.55, user ubuntu, password password, workdir `/home/ubuntu/development/tensorfoldrust`. Ship: `sshpass -p 'password' rsync -az --delete --exclude target --exclude .git /Volumes/llm/tensorfoldrust/ ubuntu@192.168.1.55:/home/ubuntu/development/tensorfoldrust/`. Box has CUDA stubs only (compile-verify); box RAM 30 GiB — use `--jobs 2` when it's loaded
- **Gates at last full count: Mac 598/0, box 483/0, 646 files staged, docs through tranche 142** (T143 nemotron encoder mid-flight, not yet gated)
- **Models dir (user directive): `/Volumes/llm/tensorfoldrustmodels/`** — holds `flash-next-6bit` (147.2 GiB, TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP, 30 shards), `qwen27-4bit` (15.0 GiB, TensorFold/Qwen3.8-27B-MLX-4bit), `dflash2` (3.6 GiB, z-lab/Qwen3.8-27B-DFlash2). This Mac has **16 GiB RAM** — FlashNext pack-parity/engine gates and any weight-resident run need a ≥192 GiB Mac; host-side gates run here
- Core rules: every ported declaration cites `file.zig:line`; never guess; kernels byte-identical; gates = full workspace tests + clippy + golden byte-parity on the Mac; compile+test on the box
- **Unaligned-safe host reads are now mandatory**: the FlashNext shards sit at odd byte offsets (header 17,713 bytes → data starts 1 mod 8); upstream survives via ARM64 unaligned loads in ReleaseFast — the port reads via chunked `from_le_bytes` (fixed across `crates/flashnext/src/pack.rs`; nemotron weights.rs uses the same pattern). The engine's own `checkpoint_metal::host::<T>()` still carries the exposure — fix in the big-Mac engine-gate tranche
- **Recurring port-bug patterns**: `p as usize >= i` treats −1 as huge (3×); Zig `{{`/`}}` prints one brace; Metal encoders from `computeCommandEncoder` are autoreleased (never release in Drop); multiple MTLDevices per test process deadlock — share one `Gpu` via `OnceLock`; Rust u32↔usize mixed arithmetic
- **Metal crate additions this session**: `OwnedBlit` (blitCommandEncoder + copy), `Buffer::{id, gpu_address}`, `Device::{residency_set, buffer_no_copy}`, `MappedFile`, `residency.rs` (ResidencySet), `keepalive.rs` (Target/tick), `Encoder::dispatch_indirect` (**selector is `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:`** — the first attempt used a nonexistent 4-part selector and threw NSException), `Pipeline::supports_indirect` (its diagnostic via `objc_getClass("MTLComputePipelineState")` returns NULL before Metal registers classes — do not call it in tests), `CompileOptions::plain()`, `sync::CommandBuffer::use_residency_set`
- **lanes crate additions**: `serial_host.rs` (the serialized native worker; Driver trait with `has_drafts` capability flag standing for upstream's `?*const fn` null check)
- **Nemotron Config migration**: the new config is `Clone` (has `Vec<Kind>`) not `Copy` — the CUDA engine/state/weights/forward files were migrated to `&Config` borrows/`clone()` calls at read sites
- Leftover diagnostic artifacts to clean: `crates/metal/tests/probe_test.rs`, `crates/nemotron/tests/probe_test.rs` (temp probe tests), scattered debug `eprintln!`s in `crates/nemotron/tests/encoder.rs`

## Work State
### Completed
- **T103–T107 qwen27 GPU chain whole**: forward.rs (Stages: begin/pre/mixer/post/finish; the real quant walk replaced T103's stub in T104 — simdgroup twins + lane adapters + ANE launches; `norm`'s no-residual bindings, `sum`'s threadgroup width, `finish`'s dropped head offsets, `mixer`'s missing barrier all fixed), gdn_pool_gpu/gdn_hook/taps (T105), decode_round Runner + simd_attention (T106), session over runner (T107)
- **T108 GLM checks + family root**: capture/trace/forced/profile/check_matmul/profile_prompt + lib.rs aggregate
- **T109 qwen27 prompt ABI**: prompt_state/prompt_state_gpu/prompt_glue/prompt_gpu (strict-fp32 fold pins, ABI sizes)
- **T110–T112, T113 core/DFlash2 grounds**: bf16_topk (+GPU), draft_ops, affine4 (+lane adapter), shared_attention, tree_round (+GPU) — all with upstream tests mirrored
- **T111–T120 DFlash2 runtime whole**: operators (Ops trait), runtime_frame (fenced parts, epoch pool), runtime_backend/context/lattice, runtime_head, runtime_model, execution dataflow, session (3 upstream tests), tree_commit_gpu, round_gpu Matcher, generation (host-controlled draft rounds), execution fake-operator tests (9, in tests/dflash_exec.rs)
- **T121–T122 qwen27 snapshot + family roots**: snapshot.rs (one-pass blit save/restore over the pool/caches/drafter ring), qwen27 + dflash family root aggregates
- **T123–T132 kimi_k3 whole** (new crate `crates/kimik3`): config, store/shards (no-copy mapped shards via `Device::buffer_no_copy` + `MappedFile`), weights (spec tables + expert pointer table via `Buffer::gpu_address`), state (KDA arenas), kernels (28 pipelines + every launch), round scratch, experts, layer, prepare, forward, parallel, family root
- **T130 FlashNext qualify host half**: admission green over the real 147.2 GiB checkpoint; pack-parity test written with the RAM guard (big-Mac gate); **caught and fixed the odd-offset alignment bug** across pack.rs
- **T133 qwen27 qualify host half**: `the_real_27b_passes_supported` + `the_real_drafter_binds_the_target` green over the real 27B + DFlash2 checkpoints (tests/qualify.rs, env-gated on `QWEN27_MODEL_DIR`/`QWEN27_DRAFTER_DIR`)
- **T134–T137 qwen27 host glue whole**: dflash/draft.rs (tap takeover/save-restore/batch), dflash/lanes_backend.rs (the lanes Backend trait's Metal half: facts/attach/draw/commit_path/commit_device/settle/absorb/tree_rows/observe/probabilities + the `to_lanes` error bridge), serial_host.rs (T136), host.rs (T137: Qwen27Driver/Snaps/Qwen27Host)
- **T138–T139 Metal residency + cache_fit**: ResidencySet/keepalive (live tick gate), cache_fit's 70%-of-RAM fit (**live bug: `else room` branch returned 0** — caught by the 256G/172G pin), sysctl/rusage readings
- **T140–T142 Nemotron Metal family (part)**: config.rs whole (quantization admission with why-reasons; **live bug: empty-dict fall-through** — the guard rides inside the arm like upstream's `if (m.count() > 0)`; both upstream tests mirrored over the pinned Lightning config), weights.rs whole (lane-tiled Tile jobs on disjoint &mut chunks over 8 workers; unaligned-safe reads), state.rs whole (Pool/Kv/Pending/Compaction/Cache/Scratch + split_k; live pool walk gate)
- Docs/ZIG-TO-RUST-MAP.md updated through tranche 142, newest-first; every completed tranche gated on both machines and `git add -A`'d

### Active
- **T143 nemotron encoder mid-flight**: `crates/nemotron/src/encoder.rs` ported (Enc with the concurrent barrier rule, Gate indirect dispatch, alongside/pipe/buf/bytes/run) but **trimmed to no tests** (126→126 lines); tests moved to `crates/nemotron/tests/encoder.rs` (integration): `the_encoder_runs_whole_threadgroups` (expects 200 ones = 2 dispatches × 100 threads) and `the_gate_runs_indirect` (expects 64 ones + tmpl [2,1,1]). The gate test's foreign exception was traced to the **wrong selector** — now fixed in `crates/metal/src/encoder.rs::dispatch_indirect` to `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:` with `self.encoder.as_ptr()` (ForeignTypeRef) as the receiver. The `supports_indirect()` diagnostic in `crates/metal/src/pipeline.rs` uses `objc_getClass` which returns NULL pre-Metal-load — that diagnostic path still panics; remove or guard it. Debug `eprintln!`s ("gate test: ...") remain in the test file; the tests have not been re-run to green after the selector fix
- Temp probe files to delete: `crates/metal/tests/probe_test.rs`, `crates/nemotron/tests/probe_test.rs`

### Blocked
- **FlashNext pack-parity + engine qualify gates**: need a ≥192 GiB Mac (the build holds every blob resident upstream's own shape; this Mac has 16 GiB). The admission half runs green here
- **qwen27 full engine golden gate**: the 15 GiB model may fit this 16 GiB Mac through Metal's mapped paging — untested; the host admission gates are green
- One flaky golden-suite failure seen once (Zig-binary server startup); green on rerun — watch for recurrence

## Next Move
1. Finish T143: delete the `supports_indirect` diagnostic call from `crates/nemotron/tests/encoder.rs` (its `objc_getClass` pre-load issue panics), remove the debug `eprintln!`s, re-run `cargo test -p tensorfold-nemotron --test encoder` to green with the corrected `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:` selector, clean up the two probe_test.rs files, document T143 in ZIG-TO-RUST-MAP.md, gate both machines, `git add -A`
2. Port `families/nemotron/kernels.zig` (303 lines — the FusedDecode kernel set, riding the ported encoder), then `forward.zig` (360), `layers.zig`/`tree.zig`/`head_tree.zig`/`mtp.zig`, then the qwen27 serve wiring (`Resident` set assembly on the new residency ground + the serve route) for the qwen27 golden gate on this Mac
3. Keep the tranche discipline: document each in ZIG-TO-RUST-MAP.md (newest-first), gate Mac + box, `git add -A` (no commits)

## Relevant Files
- `/Volumes/llm/tensorfoldrust/crates/qwen27/src/` — the complete qwen27 family: config, affine, checkpoint, weights, state, gdn_{contract,plan}, attention_plan, round_plan, session, projection, runtime_sources, quant_gpu, gpu_weights, gdn, glue, glue_gpu, attention, gpu_frame, model, forward, decode_round, host, snapshot, cache_fit, dflash/{config,weights,selector,fixtures,operators,execution,session,runtime_frame,runtime_backend,runtime_context,runtime_head,runtime_lattice,runtime_model,round_gpu,generation,draft,lanes_backend}.rs
- `/Volumes/llm/tensorfoldrust/crates/qwen27/tests/` — weights.rs, qualify.rs (real-checkpoint admission pair), dflash_exec.rs (9 fake-operator tests)
- `/Volumes/llm/tensorfoldrust/crates/lanes/src/serial_host.rs` — the serialized native worker (T136)
- `/Volumes/llm/tensorfoldrust/crates/engine/src/` — request.rs/engine.rs/event.rs/sampling.rs (the api the serial host rides); `crates/qwen27/Cargo.toml` now depends on tensorfold-engine + tensorfold-lanes
- `/Volumes/llm/tensorfoldrust/crates/kimik3/src/` — the complete kimi_k3 family: config, store, shards, weights, state, kernels, round, experts, layer, prepare, forward, parallel
- `/Volumes/llm/tensorfoldrust/crates/nemotron/src/` — config.rs, weights.rs, state.rs complete; **encoder.rs mid-flight** (trimmed, tests moved out); plus the pre-existing cuda_* halves and prefill_kernels/draft_ids/glue_math/glue_ref/native_decisions/error/uring
- `/Volumes/llm/tensorfoldrust/crates/nemotron/tests/encoder.rs` — the integration tests mid-flight (2 tests, debug eprintlns, needs the supports_indirect diagnostic removed)
- `/Volumes/llm/tensorfoldrust/crates/core/src/` — now also bf16_topk.rs, bf16_topk_gpu.rs, draft_ops.rs, affine4.rs, affine4_lane.rs, shared_attention.rs, tree_round.rs, tree_round_gpu.rs, tree_commit_gpu.rs
- `/Volumes/llm/tensorfoldrust/crates/metal/src/` — device.rs (buffer_no_copy/residency_set/gpu_address/Buffer::id/MappedFile), encoder.rs (dispatch_indirect with the corrected selector), residency.rs, keepalive.rs, sync.rs (use_residency_set/OwnedBlit), library.rs (CompileOptions::plain), pipeline.rs (supports_indirect — diagnostic, uses objc_getClass which returns NULL pre-load)
- `/Volumes/llm/tensorfoldrust/crates/glm/src/checks.rs` — the GLM dev-time checks; `crates/glm/src/lib.rs` — the family root aggregate
- `/Volumes/llm/tensorfoldrust/crates/flashnext/tests/qualify.rs` — the real-checkpoint admission (green) + pack-parity (big-Mac gate)
- `/Volumes/llm/tensorfoldrust/crates/qwen27/tests/qualify.rs` — the 27B + drafter admission (green)
- `/Volumes/llm/tensorfoldrust/kernels/metal/` — core/ (bf16_topk.metal, draft_ops.metal, shared_attention.metal, tree_round.metal, tree_commit.metal now present), kimi/ (dense, dense_mma, norms, experts, kda, mla, synth + kimi_common.h), nemotron/, qwen27/, flashnext/
- `/Volumes/llm/tensorfoldrustmodels/` — the user-named models dir: flash-next-6bit/ (147.2 GiB), qwen27-4bit/ (15 GiB), dflash2/ (3.6 GiB)
- `/Volumes/llm/tensorfold/zig/src/families/nemotron/` — next upstream reads: kernels.zig (303), forward.zig (360), layers.zig, tree.zig (189), head_tree.zig, encoder.zig (113, ported), mtp.zig, model.zig, backend.zig
- `/Volumes/llm/tensorfoldrust/docs/ZIG-TO-RUST-MAP.md` — updated through tranche 142 (T143 pending)
- `/home/ubuntu/development/tensorfoldrust/` — the box copy (rsync target)
