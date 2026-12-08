# Upstream-to-Rust Porting Plan

**Tracking issue:** https://github.com/xeonai44/TensorFoldRust/issues/1

## Baseline

- Repository: `/Volumes/llm/tensorfold`; Rust workspace: `/Volumes/llm/tensorfold/rust/`.
- Sync merge: `efe1d516`; upstream pinned revision: `ashhart/TensorFold@615568289`.
- Existing `rust/` and optimization commits are preserved.
- `rust/docs/ZIG-TO-RUST-MAP.md` is the authoritative old-port map; `rust/porting-to-rust.md` has stale work-state notes and needs refreshing.
- Post every tranche and material design decision to issue #1 with commit and verification output.

## Invariants

1. Port behavior, not line count. Do not blindly translate fixtures, generated code, or experiments.
2. Cite upstream `file.zig:line` for every ported production declaration and mirror upstream tests.
3. Metal kernels remain byte-identical to upstream and sync by hash.
4. Parity first and optimization second, in separate commits.
5. Do not claim model qualification without its real checkpoint and required hardware gate.
6. Keep numerical paths deterministic; measure TTFT, prefill/decode throughput, memory, and allocation hot paths against stored baselines.

## Tasks

### Task 1: Refresh the census and baseline

**Files:**
- `rust/porting-to-rust.md`
- `rust/docs/PORTING-PLAN.md`
- `rust/docs/ZIG-TO-RUST-MAP.md`
- new census artifact under `rust/docs/`

**Work:**
- Classify the upstream delta as production, tests/fixtures, generated artifacts, or deferred experiments.
- Record the upstream revision for each existing Rust module and list changed behavior.
- Preserve the current green workspace and Qwen3.5 golden/performance baselines.
- Replace stale work-state notes with the current Phase 3-complete baseline and hardware gates.

**Verify:** census paths exist, links resolve, no sensitive machine details are added, and the issue documents the resulting first implementation order.

### Task 2: Port recent FlashNext fixes (tests first)

**Upstream revisions and paths:**
- `17476af67`: `zig/src/families/flashnext/pack.zig` — release pack index metadata before output-buffer construction.
- `f80641196`: `engine_load.zig`, `index.zig`, `load_admission.zig`, `load_admission_test.zig`, `pack_text_only_test.zig` — refuse FSR options for bare text checkpoints.
- `9b1390290`: `load_weights.zig` — scope the seen-name set inside each opened checkpoint.

**Rust targets:** corresponding files in `rust/crates/flashnext/src/` and `rust/crates/flashnext/tests/`.

**Work:**
- Port upstream tests first and capture intended failures.
- Implement the smallest behavior-equivalent changes, preserving allocation ownership and exact refusal strings.
- Add regression tests proving one checkpoint's seen names do not affect another and metadata lifetime no longer overlaps output-buffer construction incorrectly.

**Verify:** affected tests, strict lint, full workspace, relevant real-checkpoint tests where memory permits.

### Task 3: Port Qwen4-35B-A3B 4-bit FlashNext admission

**Upstream:** `4577b4719`.

**Paths:** FlashNext `engine_load`, `engine_widths`, `index`, `load_weights`, `pack`, `pack_raw`, `replay_run`, `rows_load`, upstream fixtures/tests, and corresponding Rust files.

**Work:** mirror the fixtures/tests first; port admission, widths, packing, replay, and row loading with upstream citations; update the map and decisions.

**Verify:** fixture/admission tests, full workspace, host performance comparison, and real-checkpoint engine qualification only on adequate hardware. Clearly mark host-only completion if the 35B checkpoint cannot be qualified here.

### Task 4: Reconcile existing families and shared infrastructure

Port changed behavior in `qwen3_5`, `qwen27`, `nemotron`, `glm`, `kimik3`, `core/lanes`, `server`, `cli`, `metal`, `cuda`, `fabric`, and `cluster` in small upstream-revision tranches. Each tranche gets its own issue comment and full affected gates.

### Task 5: Add new families in qualification order

1. `qwen4`: config/checkpoint admission, weights, kernels, state, forward, backend, host, golden serving.
2. `deepseek_v41`, `gemma4`, `hy4_flash`, `inkling2`: separate tranches and real-checkpoint gates.
3. Other new families require an explicit admission decision; directory presence alone does not make them immediate scope.

### Task 6: Additional backends and platform surfaces

HIP, Vulkan, XPU/accel, vision/video, sessions, and new living/cluster surfaces follow only with a concrete use case and available hardware. Keep them from blocking core inference progress.

## Verification per implementation tranche

1. New tests fail for the intended reason before implementation.
2. `cargo check --workspace`.
3. `cargo clippy --workspace --all-targets -- -D warnings`, ignoring only the documented upstream `block` version-solution warning if needed.
4. Affected unit/integration tests and `cargo test --workspace`.
5. Release `serve_e2e` and golden byte-parity tests for affected serving paths.
6. Same-run before/after Criterion benchmarks for hot paths and Zig/Rust end-to-end comparison where applicable.
7. Update map, decisions, performance report, and issue #1 before pushing.

## Immediate next step

Execute Tasks 1–3, beginning with the FlashNext regression tests and `pack.zig` metadata-lifetime fix. Post the resulting commit and gates to issue #1.
