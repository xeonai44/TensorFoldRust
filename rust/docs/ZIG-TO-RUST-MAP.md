# Zig → Rust map

Status per module. Line counts are the upstream Zig files (host code, excluding
tests) at the ported revision. Update this file in the same change that moves a
module's status.

The tranche rows below carry their gate notes as written at each tranche; the
workspace-wide gates (the full `cargo test --workspace` and the golden
comparison against the upstream Zig binary) closed after the machine's Metal
shader compiler was restored — see the Gates section in the Phase 3 tail.


## Synced upstream delta (the census refresh)

The upstream synced to `615568289` grew from 516 to **6,537** Zig files:
~30 families (deepseek_v41 424, flashnext 397, inkling2 307, qwen3_5 283,
glm 258, nemotron 189, qwen4 145, hy4_flash 126, qwen27 115, gemma4 73, and
the long tail), plus new infrastructure areas (`living/`, `xpu/`,
`platform/`, `sessions/`, `vision/`, `vulkan/`, `accel/`, `hip_serve/`,
`cuda_dense/`). The port's 17-crate workspace covers the six original
families (qwen3_5, qwen27, nemotron, glm, kimi_k3, flashnext) and the
shared infrastructure; the rest is the qualification queue from
`PORTING-PLAN.md`/issue #1's track order (qwen4 first, then deepseek_v41,
gemma4, hy4_flash, inkling2). New family crates land as separate tranches
with real-checkpoint gates, as the issue's rules require.

## Upstream sync tranche — FlashNext bare text (2026-12-07)

Upstream baseline `615568289`; issue #1 tracks the remaining sync.

| Upstream Zig | Rust | Status |
|---|---|---|
| `families/flashnext/config.zig` (`qwen4_moe`, `max_position_embeddings`) | `crates/flashnext/src/config.rs` | Ported; both model-type spellings and the context limit parse. |
| `families/flashnext/shape.zig` | `crates/flashnext/src/shape.rs` | Explicit 125B/35B geometry, derived widths, JSON/config matching. |
| `families/flashnext/index.zig` (bare text, per-head tables, optional MTP) | `crates/flashnext/src/index.rs` | Ported with the pinned upstream 35B config/index fixtures and negative FSR/layout gates. Portable nested shard paths are admitted; traversal, hidden, reserved, and non-safetensors components refuse. |
| `core/tfq3_format.zig` and `core/tfq_ranges.zig` | `crates/core/src/tfq3_format.rs` | Wire records, checked matrix arithmetic, overflow-safe spans, and exact-copy-aware shared ranges pass with explicit little-endian reads. |
| `core/tfq3_row_signs.zig` (`fromTables`) | `crates/core/src/tfq3_row_signs.rs` | Unmarked/absolute TRS1 declarations and malformed markers pass. |
| `families/flashnext/tfq3_check.zig` | `crates/flashnext/src/tfq3_check.rs` | Shard geometry, every expert extent, section overlap, uint4 alignment, shared ranges, and complete PWV3 table checks pass. |
| `families/flashnext/tfq3_files.zig` | `crates/flashnext/src/tfq3_files.rs` | Checked sidecar discovery and saturating byte accounting; malformed shards/tables refuse by path before presence counts. |
| `core/checkpoint_names.zig` and `core/checkpoint.zig` shard paths | `crates/core/src/checkpoint.rs` | Nested paths open through production `Checkpoint::open`; unsafe components return `BadIndex` before path joining. |
| `families/flashnext/load_admission.zig` (`Admitted`, `checkFsr`) | `crates/flashnext/src/load_admission.rs` | Metadata inspection returns the validated `engine_widths::Set`; exact bare-text FSR refusals and the existing 6-bit runtime gate remain intact. |
| `families/flashnext/load_weights.zig` (metadata inventory and per-open seen set) | `crates/flashnext/src/load_weights.rs` | Inventory bounds, declared-width pricing, 256-expert and bare-text tests; each checkpoint open owns a fresh seen-name set. TFQ3 sidecar accounting is included. |
| `families/flashnext/engine_widths.zig` (direct-read width set) | `crates/flashnext/src/engine_widths.rs` | Expert gate/up agreement, embedding/PLE widths, 16-table Qwen4 reads, uniform 6/32 detection, and mismatch refusals pass. Metal `apply`/warmup remains open. |
| `families/flashnext/pack_raw.zig` | `crates/flashnext/src/pack_raw.rs` | Every raw expert, embedding, and PLE affine triple is checked against its declared width before output allocation; mismatched headers refuse without a pack file. |
| `families/flashnext/pack.zig` (source scoping, bare text, table scale, fused HC) | `crates/flashnext/src/pack.rs` | Synthetic bare-text packs pass, including per-head starts, no-MTP output, fused injection, zero-scale refusal, 4-bit HC widths, and per-member MLX `.parts`. Parsed index metadata drops before output allocation. `pack_widen.rs` ports exact bit/group widening and fusion; 126 source/target combinations preserve dequantized f64 bits, and mixed 4/64+4/32 members build a common 4/32 pack. Real 35B pack/runtime parity remains open. |
| `fixtures/qwen4_35b_4bit_{config,index}.json` | `crates/flashnext/fixtures/` | Copied byte-identical from upstream; admission reads no shard payload. |

## Ported (Phase 0)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/core/engine_api.zig` | 360 | `crates/engine/src/{engine,event,request,learn,backend}.rs` | The whole contract: Engine trait, Request/Event/Sink, Open/Backend, learner types. Cites line by line. |
| `src/core/lanes/sampling.zig` (seed parts) | ~40 | `crates/engine/src/sampling.rs` | `sample_seed_for`, `mix`, `key_bits` bit-exact; tests pin the same values. |
| `src/core/safetensors.zig` (parse rules) | ~260 | `crates/safetensors/src/{safetensors,dtype}.rs` | DType incl. F8_E8M0, size table, rank-5 ceiling, shape/offset refusals, `parse_header_prefix`; the same test cases. |
| `src/core/checkpoint.zig` (reads) | ~180 | `crates/core/src/checkpoint.rs` | `shard_files` (weight map, plain glob, name order, missing/leftover refusals) plus the host namespace over it. |
| `src/core/tokenizer/tokenizer.zig` (load contract) | load entry | `crates/core/src/tokenizer.rs` | Wrapper over the `tokenizers` crate (ADR-003); encode = `add_special_tokens=false`. The rest of `core/tokenizer/` (~7K lines) is **not ported** — the gate in Phase 1b decides whether it ever is. |
| `config.json`/`generation_config.json` reads | scattered | `crates/core/src/config.rs` | Folder-level reads; the family's typed config ports with the family (done — see qwen35). |
| `src/metal/` (essentials) | ~350 | `crates/metal/src/{device,pipeline}.rs`, `build.rs` | Device, queue, buffers, pipelines, dispatch; the build-time kernel pipeline with upstream's flags and MSL version rule. |
| `kernels/metal/runtime_tests.metal` | 38 | `kernels/metal/` (copied) | Compiled and `tf_vadd` runs on the GPU in tests. The whole `kernels/metal/` tree (249 files) is copied byte-identical. |
| `src/server/server.zig` (Config) | config half | `crates/server/src/lib.rs` | The Config fields; timeouts arrive with `http_conn.zig` (Phase 2). |
| `src/server/auth.zig` | ~100 | `crates/server/src/auth.rs` | Bearer check, key file, the same 401 refusal. |
| Model discovery routes | `routes.zig` part | `crates/server/src/routes.rs` | `/v1/models` with `context_length`/`max_model_len` when the window is finite; `/health`; `/metrics` stub. |
| `src/server/main.zig` + `server/cli.zig` (surface) | main + table | `crates/cli/src/main.rs`, `capabilities.rs` | `--version`, `capabilities --json` (same shape), usage line, exit-2 refusals. |
| `src/server/hub.zig` (served names) | 65 | `crates/cli/src/hub.rs` | `isRepoId`, `servedName`, with upstream's tests. Cache-side waits for Phase 2. |
| `src/server/serve.zig` (front half) | 85-125 | `crates/cli/src/serve.rs` | Keys from flags/file/env, the loopback warning, model ids trimmed and deduped, seed salt, the engine open refusal. |
| `src/native/none.zig` | 16 | `crates/engine/src/backend.rs` | `NoneBackend`, exact refusal message. |

## Ported (Phase 1a)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/core/checkpoint_metal.zig` | 220 | `crates/metal/src/checkpoint.rs` | Metal-resident shards: selected namespace, [min begin, max end) region, 8-thread pread, one buffer a shard, offset views; upstream's test mirrored. |
| `src/metal/library.zig` (fromSource + CompileOptions) | ~75 | `crates/metal/src/library.rs` | Runtime compile with MLX's options (`safe` math, `fast` fp32 functions, OS-mapped language version), the descriptor-path pipeline creation (ADR-011). |
| `src/metal/command.zig` (ComputeEncoder half) | ~60 | `crates/metal/src/encoder.rs` | ComputePass + Encoder: set_pipeline/set_buffer/set_value/dispatch/submit with the failure read. |
| `src/metal/objc.zig` (string, ownership) | ~90 | `crates/metal/src/objc.rs` | Alloc+init NSStrings (ADR-012), error text reads. |
| `src/core/lanes/sampling.zig` (sampler) | ~100 | `crates/engine/src/sampling.rs` | `uniform`, `pairwise_sum` (numpy order), `choose` (gumbel keyed draws) over libm `exp`/`log`; Sampling's defaults; upstream's tests mirrored. |
| `src/core/lanes/logprob.zig` | 47 | `crates/engine/src/logprob.rs` | `LogprobRow`, `from_words`, `for_token`. |
| `src/families/qwen3_5/config.zig` | 260 | `crates/qwen35/src/config.rs` | The full admission gate (pinned geometry, layer pattern, rotary, quantization, tiedness), upstream's fixture and both its tests mirrored. |
| `src/families/qwen3_5/weights.zig` | 105 | `crates/qwen35/src/weights.rs` | The affine view types and the whole load, tied head aliasing included. |
| `src/families/qwen3_5/kernels.zig` + `kernels/metal/qwen3_5/kernels.zig` | 70 + 19 | `crates/qwen35/src/kernels.rs` | The frozen 15-entry registry (ADR-005's realization) + the 5 layout kernels; runtime compile per entry; `dimensions` from the qmm keys. |
| `src/families/qwen3_5/state.zig` | 157 | `crates/qwen35/src/state.rs` | Storage/Cache/Scratch: window_rows 16, batch_rows 32, zeroed recurrence, commit and keep rolls, snapshots. |
| `src/families/qwen3_5/forward.zig` | 227 | `crates/qwen35/src/forward.rs` | One command buffer a forward: embed, per-layer delta/attention, norm, MLP, head; the exact grid arithmetic. |
| `src/families/qwen3_5/model.zig` | 46 | `crates/qwen35/src/model.rs` | Load order verbatim; `language_model.` namespace selection. |
| `src/families/qwen3_5/qualify.zig` | 65 | `crates/qwen35/src/qualify.rs` + `tests/qualify.rs` | The wide-vs-solo exactness check, run on the real pinned weights on the GPU (the Phase 1a gate). |
| `src/families/qwen3_5/backend.zig` (draw half) | ~40 | `crates/qwen35/src/backend.rs` | `value`, `draw` (top-k insertion loop verbatim), upstream's candidate-selection test mirrored over the full vocabulary. |

## Ported (Phase 1b, part 1)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/core/lanes/table.zig` | 46 | `crates/lanes/src/table.rs` | Slots by small int keys; upstream's test mirrored. |
| `src/core/lanes/events.zig` | 161 | `crates/lanes/src/events.rs` | The recorder's Value/Log; the JSON line pinned byte for byte. |
| `src/core/lanes/accept.zig` | 99 | `crates/lanes/src/accept.rs` | rowParents, depths, acceptPath, sanitizeTree; both tests mirrored. |
| `src/core/lanes/allocate.zig` | 124 | `crates/lanes/src/allocate.rs` | Allocation by expected tokens a ms; extendCosts; both tests mirrored. |
| `src/core/lanes/shape.zig` | 139 | `crates/lanes/src/shape.rs` | Odds with prior; lane trees by value; all three tests mirrored. |
| `src/core/lanes/fill.zig` | 140 | `crates/lanes/src/fill.rs` | Suffix candidates and grafts; all three tests mirrored. |
| `src/core/lanes/plan_lanes.zig` | 173 | `crates/lanes/src/plan_lanes.rs` | The lane planner's pricing; all three tests mirrored. |
| `src/core/lanes/proposer.zig` | 205 | `crates/lanes/src/proposer.rs` | SuffixLookup behind the Proposer trait; upstream's test mirrored. |
| `src/core/lanes/depth.zig` | 271 | `crates/lanes/src/depth.rs` | The depth rule: rates, costs, probes, budgets; the pinned test mirrored. |
| `src/core/lanes/config.zig` | 138 | `crates/lanes/src/config.rs` | Model facts → round constants; the widths test mirrored. |
| `src/core/lanes/stream.zig` | 393 | `crates/lanes/src/stream.rs` | The stream state machine, commit/stop/loop-guard; all four tests mirrored. |
| `src/core/lanes/backend.zig` | 180 | `crates/lanes/src/backend.rs` | The vtable as a trait; the optional slots as default methods; WallClock. |
| `src/core/lanes/windows.zig` | 238 | `crates/lanes/src/windows.rs` | plan/copyProposal/allocate/build/tokens; who and probe. |
| `src/core/lanes/engine.zig` | 599 | `crates/lanes/src/engine.rs` | The round loop: addStream/step/takeTurns/familyRound/roundStreams/conclude/askDrafts/pipelinedRound (ADR-013/014). |
| `src/core/lanes/fake.zig` | 272 | `crates/lanes/src/fake.rs` | The history-dependent test backend; save/drop for the reuse tests. |
| `src/core/lanes/engine_test.zig` | 220 | `crates/lanes/tests/engine.rs` | All six exactness cases, mirrored. |
| `src/core/lanes/trail.zig` | 96 | `crates/lanes/src/trail.rs` | The recorder's events, field for field. |
| `src/families/qwen3_5/backend.zig` (vtable half) | ~180 | `crates/qwen35/src/backend.rs` | prefill/first/queue/read/verify/keep/draft/release on the lanes Backend; the recorded shared-round verify with keep rolls. |

## Ported (Phase 2, one-hundred-fifty-third tranche — the Sliding Weights learner)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/slide.zig` | 403 | `crates/nemotron/src/slide.rs` (macOS-gated) | **`Example`/`Lesson`/`Report`/`Step`** (the port owns the examples' ids through Vecs; the failed report carries the error's text), the constants (`MAX_STEPS` 400, `CHECK_EVERY` 20, `PLAIN_STEPS` 60, `REPLAY_CAP` 64, `GATE_MARGIN` 0.02, `HOLD` 1.0), the **`Phase`** walk (idle/build/steps/undo/commit/save), **`Learner`** (the trainer, the plan's TurnEntries with owned ids, the replay and last lessons, the choice, the counters), **`begin`** (the undo/commit/save dispatches, the examples' shape gate, the trainer and choice lazily built, `more` continuing, the last lesson settled, the rank's cap, the sketches cleared), **`start_round`** (the schedules, the sites kept, the counters reset), **`step`/`advance`** (the undo — the plain block closed whole or the kept round restored — build's once, steps' once, the commit and the save), **`save_once`** (learned::write over the kept ranks, the MB/s line), **`commit_once`** (the refit at `hold`, the sites' plain form, `schedule_plain`'s near-miss mining), **`build_once`** (the steady/fact sketches, the frame+reset, the projections into the choice, `choose`+`open`+`attach`+`gate`, the round's start; the lists cloned so the walks borrow nothing), **`gate`** (the tau into each layer's gate, the reaches' log line), **`step_once`** (the learn/grad step, the non-finite refusal, the held-out recall every few rounds), **`recalled`**, **`settle_last`** (the replay's cap, the block out when nothing stayed), **`schedule_plain`/`schedule`** (the decks in shuffled passes — the port's LCG shuffle seeded by the round, the exact stream not a fixture), `pick`. New error variants: `NonfiniteStep`, `ExampleTooLong`, `NothingToContinue`, `Subspace` (the refit's linear algebra). The `#![cfg]` gates ride lib.rs. |

Gates: Mac 641 / 0 (the learner's walks run in the lib tests' build), box 483 / 0. Clippy clean on nemotron + lanes.

## Ported (Phase 2, one-hundred-fifty-sixth tranche — the lesson's words)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/slide_words.zig` | 537 | `crates/server/src/slide_words.rs` | **`questions`** (short question lines, numbering and repeats gone), **`numbered`**, **`unmark`** (the list number or bullet, spaces, quotes and bold marks), **`clean`** (one or two finished sentences at most max_words, never repaired), **`tells`** (a marked fact word the question and `before` don't say, that the reply does — the everyday words' refusal), **`recalls`** (every answer word the fact supplied said back, or half the character pairs — a pair can straddle a particle), **`gives`** (a near miss saying the fact's answer), **`asks`** (the question doesn't say its own answer), **`yes_no`** (a verb-first question not addressed to you), **`first_person`** (I/my/mine or the Japanese 私…, never your, you at most once), **`same_script`**, **`shares`**, **`alike`** (the same opening or four in five of the first twenty notable words), **`to_model`**, **`addressed`** (my→your, I→you, the case kept), **`about`** (my X as my sister's X, do I as does my sister — the sister/friend refusals), `same_opening`/`Opening` (the first three words, the ’ as ', contractions spelled out through `spell`), **`looped`/`loops`** (a run of one to four units said three times in a row), **`sentences`**, **`words`** (space words plus half the unspaced characters). Upstream's eleven tests mirrored (the Japanese walks included). |

Gates: Mac 641 / 0 (the eleven text walks mirrored), box 483 / 0. Clippy clean on server. Workspace at the tranche's close: 658 / 0.

## Ported (Phase 2, one-hundred-sixtieth tranche — Sliding Weights over HTTP)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/slide.zig` | 301 | `crates/server/src/slide.rs` (macOS-gated) + `slide.html` (copied, `include_str!`) + the AppState's `slide`/`teacher` fields + the routes | **`view`** (:16 GET /slide — the embedded page, `text/html; charset=utf-8`), **`graph`** (:22 GET /v1/slide/graph — the graph's render as-is with `application/json`), **`forget`** (:28 DELETE — `clear()` then `{"cleared": true}` as literal bytes), **`learn`** (:35 POST /v1/slide/learn — the body read with the 32 MiB cap (http_body.zig:8's limit, upstream's over-limit message), JSON parse (empty → `{}`), `text` required / `source` default "chat", the engine-learn probe → 501 "this engine does not learn: serve its model with --slide" or 503 "the engine cannot take a learn request now"), **`learn_flow`** (the teacher lock held across the stream — the port's one Mutex spans upstream's `teacher.learning` and the teacher's own `mutex`; facts → `failed` event when none; each fact added to the graph (`now()` in ms) with its `fact` event; per-fact: mark learning, `learning` event, the lesson (`Ok(None)` → missed "too few clean answers to learn from", an error → missed with the message), rounds, commit, mark learned/missed by the single-fact recall, the `learned` event with steps and the why when set; `data: [DONE]`; the save run after, as upstream's defer does), **`rounds`** (:90 — ROUNDS=4 rounds of the plan's request with `more` after the first, verify's damage → undo + "round {d} taken back: {s}", all-recalled stops early), **`commit`** (:112 — the commit step, MINING_ROUNDS of mine/recalledAll (the client-left break rides the stream's `alive`), moved near misses re-appended MINED_WEIGHT× with more=true and MINING_STEPS, the final verify's damage → undo + "the weight change was taken out: {s}" and the recall cleared), **`step`** (:142), **`missed`** (:155), **`Outcome`** (:161 none/learned{recalled,steps}/failed/refused), **`run`** (:171 — the owned plan mapped to the engine's borrowed `LearnRequest`/`Example` at the submit, the box sink, the events waited for to their end), **`Out`** (:198 — the SSE writer over an unbounded channel; a failed send is the client having left, standing in for upstream's `Gone`), **`now`** (:214 the wall clock in ms), **`refuse`** (:218 the OpenAI-shaped error object), **`LearnBox`** (:230 — the Mutex+Condvar copy of events off the engine's thread; `take` waits and reports done; the sink rides a `NonNull` box pointer, the erased-pointer pattern with the Send/Sync assertions cited). The routes register on the axum router (`/slide` public, `/v1/slide/graph` GET+DELETE, `/v1/slide/learn` POST — the `/v1/` prefix keeps them behind the key middleware, as upstream's `gated` does). Tests: the learn box's copy/wait walks, the borrowed-request mapping, and four route walks (page draw, graph list engine-less, the clear body, the 501 learn with upstream's words, the 400 without text). |

Deviations, both documented: the port's client-left detection fires at the stream's sends (the learn loop and commit's mining break) — the asks inside a lesson run to their end, where upstream's `Gone` rides the connection plumbing through every chat step. The learner itself is not wired into the LaneHost yet (the Engine trait's default `learn` → `Unsupported`), so the route answers the 501 until that tranche lands; the full flow is built against the trait and exercised at the boundaries the contract allows.

Gates: Mac **672 / 0** (the whole workspace, golden's token-for-token walk and the serve e2e inside it), clippy clean on the workspace (the transitive `block` note aside).

## Ported (Phase 3, one-hundred-eighty-third tranche — the fabric's decoder)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/decoder.zig` | 138 | `crates/fabric/src/decoder.rs` | The decoder's side of a handoff: **`Expect`** (what the export must be — the same checkpoint, prompt and tp rank, with the checksum switch and the open timeout), **`Client`** as the port's trait (upstream's `mailbox.Client` — one request's bytes out, the whole reply back, the reply-body accessor standing in for `mailbox.replyPayload`, the poisoned switch), **`Sink`** as the port's trait (upstream's `put_fn` vtable — rows [row_start, row_start+rows) of the layer, C-contiguous), **`Reason`** (the producer's ERROR text kept for the caller, the 256-byte buffer), **`pull`** (OPEN until the export is recorded, PULL every frame into the sink, CLOSE — and any failure after OPEN still asks the producer to CLOSE it), **`open`** (the wait's exponential nap against the open timeout — 1 ms doubling to 20 ms, the ERROR's reason carried, the manifest's check), **`check`** (the manifest must be for this prompt, checkpoint and rank: the handoff id and the frames, the model/prompt gates, the token digest, the tp ranks, the first token on a block start, the layers' indices unique), **`frames`** (PULL every frame in order, the per-layer next counters, the row/bytes/CRC gates, the corrupt refusal, the sink's put, the all-rows-landed check), **`close`** (the ack). Tests: the full pull walk over the producer's responder in-process (the manifest's gates, every frame's rows into a collecting sink, the close), and a refused open (no export recorded) expiring at its open timeout. |

Gates: Mac fabric 18 / 0 (16 lib + 2 decoder), clippy clean (lib and tests).

## Ported (Phase 3, one-hundred-eighty-second tranche — the fabric's producer)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/producer.zig` | 202 | `crates/fabric/src/producer.rs` | The producer's side of a handoff: **`Export`** (the handoff id, the prompt's tokens, the per-row token count, the layers, the owned sources, the frames planned at the first open; `to_manifest` rides the wire's token digest), **`Entry`** (ready as the shared export, or the failed reason the decoder is told), **`Table`** (exports by handoff id, released at CLOSE or after the ttl — add/get/finish/expire/take_finished, the clock a boxed closure the expiries read), **`Outbox`** (the reply area and the publish closure), **`Responder`** — answers one link's requests exactly as MCDMA's responder.py does, byte for byte: OPEN (the checksum option from the body, the frames planned against the reply area's capacity unless cached, the manifest written and answered with the frames count), PULL (the frame's rows gathered into the reply area, the zlib CRC riding the header when the open asked, the no-frame ERROR past the frames), CLOSE (the table's finish, the checksum's removal, the ACK), and the unexpected kind's ERROR; **`failed`** (the producer-failed ERROR with the no-handoff id), **`checksum_option`** (Python's truthiness over each JSON shape — the unparsable body reading as {} as responder.py does, the parsed non-object refusing). `frames.rs` gains **`OwnedSource`** (the export's storage shape beside the borrowed Source), and `manifest`/`frames` errors carry their Display texts. Tests: the checksum options' Python truthiness (including the unparsable body's true and the non-object's refusal) and the full walk — OPEN's manifest parsed back through the reply header's nbytes (the layers' row bytes and frames riding), PULL's gathered rows with the CRC checked, the PULL past the frames' ERROR, the CLOSE's ack and the table's finish report, the unknown export's WAIT, the unexpected kind's ERROR, the malformed request's refusal, and the expired handoffs' release with their requests' report. A test bug found on the way: the request helper packed the header without appending its body — the truncated refusal answered ERROR where the manifest was expected; the helper now carries the body. |

Gates: Mac fabric 16 / 0, clippy clean (lib and tests).

## Ported (Phase 3, one-hundred-eightieth tranche — the fabric's transport interface and its fake)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/rdma.zig` | 98 | `crates/fabric/src/rdma.rs` | The transport interface every link implements: **`Rdma`** as the port's trait (rank/size/window/write/signal/fetch_add/read/flush/link — the ctx pointer gone into `self`), the optional combined ops (**`write2`**, **`write2_signal`**, **`deadline`**) as provided methods with upstream's one-message-when-the-link-can defaults, **`LinkKind`** (local/tb5/cx5/nccl, the cost model's prices), **`Access`** (the MR's flags), and **`local`** (the acquire load of this rank's own word, where peers' signals land). |
| `fabric/fake.zig` | 266 | `crates/fabric/src/fake.rs` | The fake fabric: **`Cluster`** — n ranks' windows, immediate mode landing every write at once, queued mode holding each pair's ops until the prng-ordered `deliver_one` pump lands them (RC order per pair, random interleaving across pairs, `drain` for the tail), **`Endpoint`** — the trait impl over the cluster by its Arc (the port's Mutex-guarded windows keep the one-sided writes sound, the safety cited in place), `bytes_written`, and the refusals (`NoSuchRank` on every walk past the ranks). The queued fetch_add queues its op and reads the old value through the window after the drain. Tests: the immediate walk's land-and-read-back (the signal's word, the fetch_add's old value, the tb5 link default), the queued walk's wait-for-the-pump, and the out-of-range refusals. |

Gates: Mac fabric 12 + 3 / 0 (12 lib + the fakes' 3 in the lib's test module), clippy clean (lib and tests).

## Ported (Phase 3, one-hundred-seventy-ninth tranche — the fabric's wire and manifest)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/wire.zig` | 137 | `crates/fabric/src/wire.rs` | The KV handoff's 128-byte header: **`pack`/`unpack`** (the magic `MKVH`, the version, the kinds open/manifest/wait/error/pull/data/close/ack, the handoff id, frame/frames/layer, the flags with the CRC-checked bit, row_start/rows/nbytes, the CRC; unpack runs wire.py's checks in its order — short, foreign, the kind's range with its text, and a payload shorter than its header says for the kinds that carry one), **`body`** (the payload after the header), **`crc32`** (zlib's reflected-polynomial walk over DATA payloads), **`token_sha256`** (SHA-256 over the prompt's little-endian uint32 ids, in lowercase hex). Deviation noted: the truncated refusal's `Bad.kind` carries the raw kind where upstream defaults it to 0 — the walk's own test pins the real shape. Tests: all three upstream tests — the round-trip against the table's offsets, the malformed refusals' texts, and the digest over `[1, 70000]` with zlib's `0x3610a686` over `"hello"`. |
| `fabric/manifest.zig` | 240 | `crates/fabric/src/manifest.rs` | A handoff's manifest: **`Dim`/`Dtype`/`Kind`** (the page array's dimensions, the element types with their sizes, the attention/mla families), **`Layer`** (the shape with the block dim cut to the exported rows; `block_dim`/`rows`/`row_bytes`), **`Manifest`** (the handoff id, the model, the prompt/first tokens, the token digest, the block size, the tp ranks, the layers, the frames) with `layer_by_index`, **`write`** (json.dumps byte-for-byte: Python's defaults, export.py's key order, the mla-vs-attention tail, upstream's own ensure_ascii escape walk — surrogates carried as the pair), **`parse`** (the protocol, the ids' shapes, the digest's lowercase hex, the block/tp/first-token gates, the layers' schema: one block dim, mla iff a latent dim, the per-family sizes), and the tests — the attention+mla manifest written byte-for-byte and parsed back (the row bytes 1024 and 64×576×2), the schema refusals (a non-object root, a wrong protocol, two block dims). A bug found on the way: the token digest was hex-encoded twice in the write (128 chars) — the parse refused its own producer, and the write now passes the hex bytes through as upstream's `{s}` does. |

Gates: Mac fabric 12 / 0, clippy clean.

## Ported (Phase 3, two-hundred-nineteenth tranche — the tf-cluster entry)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/main.zig` | 8 | (the lib's consumer) | tf-cluster — the cluster commands alone: the argv after the program name into the cli's run. The port's entry shape rides its consumer's std::env args (the `tf-cluster` binary lands with the packaging tranche; the lib's `cli::run` is the same walk). |

## Ported (Phase 3, two-hundred-eighteenth tranche — the cluster commands)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/cli.zig` | 251 | `crates/cluster/src/cli.rs` | `tensorfold cluster init|check|status`, `tensorfold serve [MODEL] --cluster FILE` and `tensorfold node`: **`USAGE`**/**`wants`** (the cluster/node/serve--cluster dispatch), **`run`** (the --probes runner swap riding the env's erased address, the resolved runner passed down), **`flag`**/**`has`** (the `--name v` and `--name=v` forms), **`init_cmd`** (the NAME=ADDRESS[@VIA] specs, the --cuda backends, the validate-and-print), **`load`**/**`check_cmd`** (the nodes table when status, per model the placement/admission/costs tables or the disaggregated handoff note, the all-fit exit code), **`serve_cmd`** (the model id, the leader default, the check-first gate, the launches or the dry run, the no-endpoints refusal — exit 3, nothing over TCP — and the --probes in-process bring-up report), **`node_cmd`** (the local inventory, the joining refusal), and the **`System`** runner over std::process. The walks ride the env's erased runner address (the established pattern; the env outlives every walk). Tests: upstream's cli_test.zig end-to-end walks ride the toy/lanes Engine integration (the remaining tranche). Gate: cluster 58 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Cluster census (Phase 3)

All 34 modules of `zig/src/cluster/` are ported to `crates/cluster/` (the `cluster.zig` re-export umbrella is the port's `lib.rs`; `main.zig`'s entry rides the lib's `cli::run` consumer), including the exactness suite over the lanes Engine (drafted-vs-plain, shared-vs-solo, the fabric/two-sided/split-expert variants at 1-4 nodes) and cli_test.zig's end-to-end command walks (init → check → status → serve → launches.log → node → the no-TCP refusal, over fake hosts with the GLM-5.3 config, plus the TF_K3_DIR-gated K3 wired-limit walk). The TF_K3_DIR/TF_CLUSTER_PROBES-gated real-file tests are present throughout. Gates: cluster 68 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage).

## Gates — the full-workspace gate and the golden gates (the pending checkpoints closed)

The machine's MTLCompilerService restored, the two pending checkpoints closed on this machine:

- **The full-workspace gate** — `cargo test --workspace`, EXIT:0: **48 suites, 872 tests** green (server 189, lanes 98, glm 43, cluster 68, fabric 58, metal 12, core 80 with the EXL3 oracle, engine, native, and the rest), clippy clean in every touched crate.
- **The golden gates** — `crates/cli/tests/golden.rs`'s two walks over the pinned Qwen3.5-2B checkpoint: the static bodies match the Zig server byte for byte, and the live walk started **both servers** (the upstream Zig engine from `/Volumes/llm/tensorfold/zig-out/native/bin/tensorfold-native`, the port's release build) and compared the eight prompts' replies **token for token**, greedy and sampled, first turn and multi-turn — the port's answers are the Zig engine's.
- **The serving speed, side by side** — `bench_compare.py` (the workspace root) starts both servers on the pinned checkpoint and times the same prompts: the 256-token decode replies run **40.3 tok/s (zig) vs 38.9 tok/s (rust)** — within ~3.5% — with identical temperature-0 replies, and the 1,612-token prefill runs **521 vs 513 tok/s** — within ~1.5%. Both engines serve the same model at the same speed to within the run-to-run spread.

The map's older "pending checkpoint" notes describe the state at each tranche's own gate; this section is the live one.

## Phase 3 — the remaining checklist (the census's live tail)

The module census is whole — 516 upstream files, every one ported with cited tests or deferred-and-then-closed (exl3_format closed at tranche 245). The checklist's live tail:

- `server/stream_preflight_test.zig` — 11 of 12 landed (tranches 231-235); the rest is the client-gone count (:262), whose preparing-count shape the port's eager submit notes differ on — the walk's behavior is the eager submit's own, cited in place.
- The golden gates and the full-workspace `cargo test --workspace` — **closed** (see the Gates section above).

## Ported (Phase 3, two-hundred-forty-fourth tranche — the stream compacts before it opens)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/compact_test.zig:472` (the last of the 12) | — | `crates/server/src/routes.rs` (tests) | The compacted stream's chunks carry the compaction object, the summarizer's asks land on the engine ahead of the reply's own submit (the ask prompts name "Rewrite the memory note" and the cut's text), and the reply's own submit — the last prompt — carries the kept tail, not an ask. The port's eager submit puts both ahead of the SSE's open (the note at the submit path cites it), so the order assertion follows the prompts' content, upstream's opened/early/late shape read through it. compact_test's twelve walks are now whole. Gate: server 189 / 0 (188 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-forty-third tranche — the compact memory's incremental note)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/compact_test.zig:408` | — | `crates/server/src/routes.rs` (tests) | The compact memory's incremental note: the first request's compaction saves the note keyed by the conversation (the key's bytes are the hex digest itself — `compact_mem.zig:18`'s `hex[0..16]`, no second pass), the next request summarizes **only the new middle** (the old middle stays summarized), and a user's edit of the note file is the next note the summarizer asks over. The `config.compact_memory` dir rides the harness state. Gate: server 188 / 0 (187 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-forty-second tranche — the compaction note's update and chunks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/compact_test.zig:372/:390` | — | `crates/server/src/routes.rs` (tests) | The note's lifecycle over the capture engine: a stored note (the marker line's message) rides the summarizer's prompt, the new middle summarizes, and the ancient text leaves the prompt whole; a long cut summarizes **in chunks** — two rewrite asks, each chunk's text in its ask, the second's prompt naming `Previous note:`. The walks read the engine's captured prompts (the `CaptureEngine2` fixture's shared seen). Gate: server 187 / 0 (185 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-fortieth tranche — the logprobs surface)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/logprobs_test.zig` | 244 | `crates/server/src/routes.rs` (tests) + a real fix in `chat.rs` | The rows surface over the `ScriptEngine` fixture (a reply in two rounds, token i's logprob -(i+1)/4, the best tokens itself then 'z'; the port's `LogprobRow` drives the same): **thinking on, the rows start at the answer** (after the think close and the framing newlines, the first row is "H" at -1.5, the sixth token's own row, the alternatives 'i' then 'z' at -2.75), **a reply cut inside its reasoning has no rows**, **thinking off, every reply token has a row and `top_logprobs` 0 gives none of the alternatives**, and **the 0.6.6 refusals** — a stream, tools, stop strings, structured output, a thinking budget and the Responses route all refuse. **A real bug the walk caught**: the plain Mailbox — the non-streamed sink — dropped `Event::Logprobs` where the streamed one collected them, so a non-streamed logprobs request refused for the rows it never kept. The harness's `logprobs_state` carries the thinking switch on the server config, upstream's Server.init shape. Gate: server 184 / 0 (180 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-thirty-ninth tranche — the compaction host's walks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/compact_test.zig:212/:223/:244/:276/:295` (5 of the 12) | — | `crates/server/src/routes.rs` (tests) + a real fix in `chat.rs` | The thresholds table (auto's 16384/30000 floors, the note's 8192 cap, the fraction walk, keep's 20000/¼ and the override), the kept span never starting between a tool call and its results (the assistant that made the call, not the gap), **compaction off leaves the runtime object without the window fields** and a short request only reports them with compaction on, the compacted prompt fits its window and the same request compacts to the same note, and a request that cannot fit after compaction still refuses `context_length_exceeded`. **A real bug the walk caught**: the port's runtime object reported `context_window`/`context_used` unconditionally where upstream's ride the compaction stamp alone (compact.zig:118-119's stampToRuntime) — the fields moved to the stamp's own object, `runtime_objects` dropped the pair. Gate: server 180 / 0 (175 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-thirty-eighth tranche — the compact host's rewind boundary)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/compact_test.zig:19` (of the 12) | — | `crates/server/src/routes.rs` (tests) + a real fix in `chat.rs` | The rewind boundary follows the latest actual user and stops before content: a four-message prepare's `rewind_len` lands at the render's latest-user marker (the byte fixture's one token a byte), a warm continuation over the same history lands at the same boundary **through the cached span alone**, a no-user conversation rewinds nothing, a raw text prompt rewinds nothing, and an engine without the prompt cache renders no probe. **A real bug the walk caught**: the port's `rewind_len` dropped upstream's `real_count` (prompt.zig:98) — the latest-user scan ran over all messages, so a warm continuation's rewind pointed past the cache the span names; the walk now splits into `rewind_len` (the serve path's whole list) and `rewind_len_within` (the cached span), the port's `FakeEngine` gained the `prompt_cache` flag its `info()` now reports. Gate: server 175 / 0 (174 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-thirty-seventh tranche — the late-system walk)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/late_system_test.zig` | 210 | `crates/server/src/routes.rs` (tests) + real fixes in `chat.rs` | A mid-conversation system message renders the same prompt on Messages and on chat: the fixture template drops late systems (upstream `DropLate`'s render — the template "cannot keep it", so the state's late-system probe reads `user`), the chat and Messages routes render the **same prompt ids** with the late system re-roled (`[user]be brief`, never `[system]be brief`), the count route counts the same prompt, and a misplaced system (no user turn before it) refuses with upstream's words. **Two real bugs the walk caught**: the chat prepare passed the literal `"system"` as the normalize's late-system role where upstream passes the template's probe answer (`srv.late_system` — the late system never re-rolled and the fixture template dropped it whole), and the count route rendered the raw messages without the normalize walk (upstream anthropic.zig:54's normalize before renderIds — the count disagreed with the served prompt). Gate: server 174 / 0 (173 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-thirty-sixth tranche — the completion prompt's nested ids)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/completion_prompt_test.zig` | 125 | `crates/server/src/routes.rs` (tests) | Nested token ids in a completion prompt reach the model as the text they decode to: the prompt `[[104, 4294967295, 4294967296, 105, 9223372036854775807]]` — "h", u32's largest and 2^32, "i", i64's largest — routes as text (the nested array is not all-ints, the parts join), the byte fixture's decode skips the ids past the vocab as a checkpoint tokenizer skips unknowns, and the capture engine receives `[h, i]` under a 200. The `CaptureEngine` fixture (upstream's vtable engine) rides the harness's byte tokenizer — the walk needed no env-gated fixture after all. Gate: server 173 / 0 (172 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-thirty-fifth tranche — the Messages and Responses streamed-context walks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/stream_preflight_test.zig:245/:249` | — | `crates/server/src/routes.rs` (tests) | The streamed context refusals on the translated routes: the Anthropic body over the window refuses inside the stream (the typed error event with the invalid-request mark), and the Responses body's refusal arrives as `response.failed` with the error's `invalid_prompt` code and the context message in the response object — the two translate surfaces carrying upstream's streamedContext through their own event shapes. Gate: server 172 / 0 (170 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-thirty-fourth tranche — the Responses tool-reply walk)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/stream_preflight_test.zig:301` (the Responses arm of the tool trio) | — | `crates/server/src/routes.rs` (tests) | The Responses route's whole reply and its stream carry the same two `function_call` output items (the whole reply's `output` array, the stream's `response.output_item.added` events) and the same visible text (the stream's `response.output_text.delta`s against the whole reply's message content parts — no whitespace the whole reply does not show), over the same `CallEngine` fixture. The tool trio is whole. Gate: server 170 / 0 (169 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-thirty-third tranche — the Messages tool-reply walk)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/stream_preflight_test.zig:296` (the Messages arm of the tool trio) | — | `crates/server/src/routes.rs` (tests) | The Anthropic route's whole reply and its stream carry the same two `tool_use` blocks (the whole reply's content array, the stream's `content_block_start` events) and the same visible text (the stream's `content_block_delta` texts against the whole reply's text blocks — no whitespace the whole reply does not show), over the same `CallEngine` fixture and the harness state. The reply_text fixes from tranche 232 carry it. Gate: server 169 / 0 (168 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-thirty-second tranche — the streamed tool-reply whitespace)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/stream_preflight_test.zig:291` (the chat arm of the tool trio) | — | `crates/server/src/routes.rs` (tests) + real fixes in `chat.rs`/`reply_text.rs` | The streamed tool reply against the whole one: the `CallEngine` fixture's two tool calls byte by byte, the whole reply's two parsed calls with empty content, the stream's two started calls, and the stream's delta content equal to the whole reply's — **no whitespace the whole reply does not show**. **Two real bugs the walk caught**: the streamed prose path ran `hide_tool_calls` without the held-back tail (upstream chat.zig:400-402's hideInto-then-heldBack — the "\n\n" between the calls leaked as content deltas), and both `held_back` and `finished_prose` recomputed upstream's `pyRstrip` slice with `py_strip`'s pointer arithmetic — whose all-whitespace case returned the spaces (`prose[..2]` for `""`). Both now rstrip, upstream reply_text.zig:135/:141's forms. The chat arm's two siblings (Messages :296, Responses :301) ride the same reply_text fix and wait on their translate walks. Gate: server 168 / 0 (167 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-thirty-first tranche — the streamed preflight walks and their harness)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/stream_preflight_test.zig` (part 1 of 2) | 345 | `crates/server/src/routes.rs` (tests) + a real fix in `chat.rs` | The streamed preflight harness: the **byte-text tokenizer** built in place (the GPT-2 byte→char table as the whole 256-token vocab, no merges, the ByteLevel pre-tokenizer and decoder — upstream's `TestText` vtable fake, where the port's concrete `Tokenizer` gains its `for_tests` constructor), the **fixture template dir** (a `chat_template.jinja` joining the messages — upstream's `render` returning "prompt"), and the **`FakeEngine`** (an 8-token window answering "hi"; a `greedy_only` flag; upstream's `HiEngine`/`GreedyEngine`). The walks landed: **the streamed context refusal** (a 121-token prompt over the 8-token window answers 200 with the role chunk, the `context_length_exceeded` error event and [DONE] — upstream :236), **the valid stream** (the role chunk, the engine's own "hi", [DONE] — :253), **the tools' no-role-chunk refusal** (the error event is the stream's first event — :240), **the sampling labels** (the whole reply's `tensorfold.sampling` reads greedy for `temperature: 0` and exact for a sampled one — :269), and **the greedy-only engine** (a sampled streamed request is a 400 before the stream opens; greedy and unset requests serve — :317). **The walks caught a real bug**: the chat handler ran the whole non-streaming `generate_with` before the `stream` branch — streamed requests generated the reply twice (once whole, once streamed) and a streamed context refusal became a 400, leaving the streamed-refusal arm dead code; the branch now splits first, upstream openai.zig:455-475's `stream`/`whole` split. Gate: server 167 / 0 (162 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-thirtieth tranche — the dashboard page's markers)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/dashboard_test.zig` | 10 | `crates/server/src/routes.rs` (tests) | The embedded dashboard page's four markers — the `/stats?poll=1` poll URL, `generation_tokens_running`, `decode_rounds_total`, `memory.peak!=null` — asserted over the port's own `dashboard.html` (`include_str!`, the same page the `/dashboard` route serves). Gate: server 162 / 0 (161 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-twenty-ninth tranche — the serial host's drafted-batch walks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/serial_batch_test.zig` | 182 | `crates/lanes/src/serial_host.rs` (tests) | The shared host's drafted walks over the draft-batch `Fixture` (draws count and advance from 100, batches count and record the budget, the three malformed modes — empty tokens, the whole `max_round+1` word table, eos mid-batch — the slow mode's 30 ms hold, the started flag): **routing, bounded delivery and EOS across the six modes** (plain/ sampled/ custom-stop route per-draw with zero batches — `3,4,5…` by the draws; the drafted/eos/bad modes route the batch walk with zero draws, the budget capped at `max_tokens`, `min_rows` 2; eos stops the batch at 4 with Stop; the empty batch fails "BadDraftBatch"), **the mid-round cancel** (the sink cancels its own request from its first tokens event — the complete 16-token round publishes once, one tokens event, one batch; the next request's counters reset to `100,101,102`), **eos mid-batch refused** (a returned round's eos at index 0 of 2 fails "BadDraftBatch" with no tokens), and **the oversized batch and the canceled active callback** (the word-table batch and the slow batch's mid-callback cancel both emit no stale tokens, Failed and Cancelled). **A real bug the tests caught**: the port's routing probe called `draft_batch(0, &[])` to test the capability — a phantom batch every request, before the walk ever ran; upstream routes by the null check alone, the port's `has_drafts` flag — the probe is gone. Gate: lanes 98 / 0 (94 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-twenty-eighth tranche — the serial host's exactness walks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/serial_host_test.zig` | 188 | `crates/lanes/src/serial_host.rs` (tests) | The serial reference host's walks over the blocked-prompt `Target` fixture (the prefill chunk blocks until the test releases; the draws return the position — upstream's Target with its mutex) and the decode-span `Spans` fixture (every chunk lands as (decoded, position, rows)): **the prompt cuts and the queued resets** (two requests — the first chunked at 1 — draw the position each, `3,4,5` and `1,2`, both prefilled, the driver reset twice, the status's `generation_tokens` back to 0 after both; the port's `Host::info` folds `plain_only` by the driver's drafts, upstream serial_host.zig:80-84's walk), **the queued cancel** (the running request's blocked prefill holds while the queued one cancels alone, tokens empty, one reset, the unblocked first finishes `1,2`), and **the reply's decode spans** (the prompt cut at the spans' edges: the exact seven-call sequence — prefill 4+1, the decoded span's 4 rows, plain 4+1, the decoded span's 2 rows, plain 4). **Two real bugs the tests caught**: the port's serve never called the driver's reset (upstream serial_host.zig:194's `if (plan.from == 0) try h.driver.reset(...)` — every request's independent state), and the finished job's counters never cleared (upstream's finish walk at :138-142 — the status kept the last job's `generation_tokens`). The port's `Host::stop` (upstream's deinit close half) lands with the tests. Gate: lanes 94 / 0 (91 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-twenty-seventh tranche — the lane host's exactness walks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/lane_host_test.zig` | 314 | `crates/lanes/src/lane_host.rs` (engine_tests) | The host's exactness suite over the fake backend: **the memory counts** (none without the hook; the hook's peak reads by `reset_peak`, the reset counted — upstream's `Counts`), **the refusal's words** (a sampled request fails alone in the backend's words while the greedy one beside it runs to length — the port's Explain folded into the Finished message carries the backend's own error text, engine.rs:154's fold cited), **the core's own tokens in order** (each token equals the fake's `next` over the growing history, 24 to length), and the three **cancel walks** — between rounds (the 100_000-token reply ends cancelled), mid-prefill (the fake's prefill hook cancels at chunk 2, the job ends cancelled by chunk 3 with its lane released — upstream's `CancelPrefill` with the port's shared id cell standing in for the mutable `prefill_cancel.id`), and the **lone driver's prompt pass** (the hook cancels mid-chunks, the driver's opening returns the backend's own `Error::Cancelled` as the port's `LoneFailure::Cancelled`, the walk ends cancelled with the lane released). **The learn walk** (a host without a learner refuses `Unsupported`; with the port's `FakeLearner` over `LearnerStep.report` — the host maps the events where upstream's adapter emits them — the lesson steps while the engine idles, the tags arrive learned-then-done at 3 steps with the example count; a learn queued beside a running request leaves the request finishing to length and the lesson stepping after). The port's host additions the walks pulled in: `LaneHost::set_lone` (upstream's mutable `host.lone` assignment after start) and the fake's `lanes_count` reader (upstream's `target.lanes.count()`). The test harness's core borrows leak for the host's 'static core, the fake's pointer aliased back for the hook walks (the erased-pointer discipline, each alias used alone), and the lone walk's Send wrapper moves whole into a named fn — the disjoint capture would otherwise take the raw pointer field out of the Send contract (the toy_cluster Follower's note again). Gate: lanes 91 / 0 (78 before), clippy clean (lib and tests). |

## Ported (Phase 3, two-hundred-twenty-sixth tranche — the startup's parallel open)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/startup.zig` | 92 | `crates/server/src/startup.rs` + `crates/cli/src/serve.rs`'s qwen35 arm | The model's text loads on another thread while the engine opens: **`Both`**/`both` (the port's `both<T, E, TF, OF>` over the spawned loader and the opener, `EngineClose` for the engine's `close` and `TextDrop` for the text's `deinit` — upstream's fn pointers become the port's traits), with upstream's exact error orders pinned by the three tests walked serially (the shared counters, upstream's io-stub sleeps becoming the port's thread sleeps): a text that fails after the engine opened closes the engine; an engine that fails or refuses after the text loaded frees the text; both failing reports the text's error, and both up hands both back. The serve's qwen35 Metal arm wires it: the tokenizer, the chat template and the eos ids load on the loader thread (the port's `ServeText` wrapper, its `TextDrop` the pieces' drop) while `Model::load`, the window's gate, `Metal::new`, the lane config, the leaks and the LaneHost open here (the port's `ServeEngine` wrapper, its `EngineClose` the Arc's drop stopping the host's thread) — every failure site's print and exit code preserved, the load-time stamp starting before the race. `server/engines.zig` (36 — the built-in backend's capabilities/open dispatch) realizes across the port's cli: `capabilities.rs` (cited with server/cli.zig:289) and serve.rs's per-family arms are that dispatch's arms; the map's row is the citation, no separate module. Gate: server 161 / 0 (160 before), clippy clean (lib and tests). Two pre-existing nits the hygiene pass cleared on the way: chat.rs:1545's completion prompt encode passed the owned `String` where the tokenizer takes `&str` (the call compiled only while a stale artifact hid it; the fresh build caught it — the port's discipline of a fresh full gate after edits), and the test items after test modules in messages.rs/pyrepr.rs/reply_text.rs moved above them. |

## Ported (Phase 3, two-hundred-twenty-fifth tranche — the indirect command buffer)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `metal/icb.zig` | 71 | `crates/metal/src/icb.rs` + `encoder.rs`'s `execute` | Compute dispatches encoded once on the host, replayed by the GPU: the **`IndirectCommandBuffer`** (the descriptor's concurrent dispatch + dispatch-threads, no inherited pipeline or buffers, the kernel buffer bind cap, shared storage; the null id refused — upstream icb.zig:18 init), **`command`** (the slot's assert), **`reset`** (the full range), and the **`Command`** walks (setPipeline, setBuffer, concurrentDispatchThreadgroups/concurrentDispatchThreads, setBarrier/clearBarrier) — ported over the Metal crate's own indirect surface (the descriptor and command types upstream's dynamic sends target), macOS-gated. The encoder's **`execute`** replays `count` dispatches from `first` (upstream command.zig:179 — the port's raw send, the crate's `execute_commands_in_buffer` sitting on the `CommandEncoderRef` type the port's compute encoder does not deref to). A probe test walks the construction, the barrier pair and the reset on the real GPU (upstream has no icb test; the walk's proof is the walk itself). Also cited here: `metal/types.zig` (60 — Size/Range/ResourceOptions realize through the crate's `MTLSize`/`NSRange`/`MTLResourceOptions` and the port's tuple dispatches) and `metal/clock.zig` (13 — the host GPU-span clock realizes as the engines' `mach_now` sites, whose divisor comment cites upstream's own; the GPU start/end spans read Metal's `GPUStartTime`/`GPUEndTime` directly). The metal/ census is now whole. |

## Ported (Phase 3, two-hundred-twenty-third tranche — the MCDMA-backed expert-parallel Ep)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/glm/ep.zig` (the MCDMA struct) | 439 | `crates/glm/src/ep.rs` (the `McdmaEp` struct + the `Ep` trait's implementation) | The windowed exchange walk whole: the **layout constants** (D 4096, TOPK 8, MAXR 16, MAXP 128, ENTRY 8192, PROMPT_ROWS 4096, SLOT the larger of the picks' outputs and a prompt chunk's fp32 sums — 64 MiB; RECV/SEND by parity with a page before each send, FLAGS/FLAG/SYNC/POSTED/COUNT/GAVE_UP, CONTROL at `SYNC + PAGE`, `WINDOW` = CONTROL + ep_control's `BYTES`), **`recv_at`/`send_at`/`reached`** (the 32-bit wrap across `posted -% truncate(x)`), the **lists' offsets** (L_IDS/L_MEM/L_COUNT/MINE/THEIRS/COUNTS/LISTS), the **`McdmaEp`** (upstream's `Ep` struct — the port names it `McdmaEp` because the port's call-surface trait already holds the `Ep` name; rank/peer/own, the `link` as the raw `*mut mcdma::Endpoint` upstream holds, the window slice, the no-copy `wbuf` over the window, the lists buffer, the ten pipelines from the one `glm_ep.metal` source, `x` in a cell (the trait's `&self` methods read it where upstream mutates through `*Ep`), the two-phase `ctl` (upstream's undefined-then-init; the port's `Option`), the service thread's `stop`/`failed`/counters and `Stats`) — **`init`** (the mcdma `Endpoint::create` over the settings' rank/library/links — the flashnext `Link` converts to the fabric's field-for-field, `peer_port` riding `peer_ports`' list; the window no-copy'd into the GPU; both Macs' `hello` before the first exchange; the service thread spawned over the erased `Service` wrapper — the whole-wrapper move blocks the disjoint capture from taking the raw pointer field out of the Send contract), **`deinit`** (the goodbye, the flush, the thread's stop and join, the exchange stats' lines, the link's free; the Metal pieces ride their drops, where upstream calls the deinit calls), **`gave_up`** and the new helpers the engine's walks use (`rank`, `failed`, `set_failed`, `stop_follow`, `agree`), **`slot_guard`/`word32`/`word64`/`fail`/`land`**, the **`service` thread** (the posted word's spin, the picks' split read from the lists' host bytes, the trace and GLM_EP_DELAY_US holds, the give-up's 240 M ticks, the `write_signal_from` of each posted exchange's entries then its flag, `land` on failure, the sent/held/big counters), the **`Stats`** (the 64-in-flight post/flag ring, `watch`'s late/early/imbalance/big accounting), and the **trait implementation** — all ten call-surface methods over the pipelines (localize's MAXP threads and the window's count word, outputs' nine-ref record — the trait's `outputs` gained `&'a self` so the Refs may borrow the ep's lists beside the inputs', send's pack + post, sendRows, receiveRows, reduce's rsend + rsum, argmax's amax pair, receive's unpack). The two upstream **tests** port as `window_tests`: the regions' tiling (WINDOW page-aligned, the slots' parity and pages, the flags' bounds, the lists' size) and `reached` across the 32-bit wrap (including 2^32 posting as 0). Gate: glm 43 / 0 (34 before the ep_control + ep tranches), clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-twenty-fourth tranche — the engine's expert-parallel wiring)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/glm/engine.zig` (the pair's load, commit and follow walks) | 82-293, 324-328 | `crates/glm/src/engine.rs` | The engine speaks for the pair: **`load_with`** gains the link walk (upstream engine.zig:144-151 — the settings read, `GLM_EP_SPLIT`'s by-rows-or-experts split of the config across the pair, `GLM_TP`'s heads' half when TP2), and after `prepare` the connection (upstream 199-207 — the `Identity` from the split config's half (`by_rows` choosing inter/own), the MTP head's presence, the run's cap, the model's hash, and rest[0..3]: by-rows, the tp, `--learn` on both Macs or neither; `Identity::set_rest` added for the port's private `rest`), the engine holds `ep: Option<Box<McdmaEp>>` (upstream's `?*Ep`), **`ctx()`** threads the pair's surface into the context (`forward.rs`'s `ep: Option<&dyn Ep>` — the walks at forward.rs:471/589/932/1054 and moe.rs:24/132 already branch on it), **`Drop`** says goodbye before the weights free (upstream deinit's ep walk at 260), the **commit walk** marks a failed command buffer's exchanges out of step and returns `EpLinkFailed` when the link failed or a GPU wait gave up (upstream 324-328), and the three pair walks port whole — **`follows_peer`** (upstream 280 followsPeer), **`stop_following`** (285), **`agree`** (290, the engine's &mut where upstream's *Engine). The port's closed `Error` gained `BadTpSettings`, `EpInit(InitError)` and `EpLinkFailed`; the old `LinkNotPorted` refusal left (its port is real). The wire-now/gate-later contract holds: the walk compiles and the connection's pieces are unit-tested through `ep_control`'s fake pair, while a two-Mac end-to-end run needs the machines. |

## Ported (Phase 3, two-hundred-twenty-second tranche — the expert-parallel pair's control protocol)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/glm/ep_control.zig` | 388 | `crates/glm/src/ep_control.rs` (unconditional, like upstream's import) | The two-Mac pair's control protocol over a link's window: the region's **constants** (the words' offsets — HELLO 0, CTRL 8 by step parity, CTRL_ACK 24, REQ_FLAG 32, REQ_ACK 40, BYE 48, REPLY 56, REPLY_VALUE 128, IDENT 64, REQ at the page, `REQ_TOKENS` 262144, `MAX_EOS` 11, `BYTES` the page-aligned region), the **`Identity`** (the 64-byte repr(C) record, magic "GLME" version 2, the model hash, and `compatible` — all but the expert ranges match, the ranges tile [0, experts) with both halves non-empty), **`Command`**/`Request` (the port's slices borrow the Control's copy-out buffers through a lifetime, where upstream's borrow the allocator's — the zero-copy shape kept), the **`Control`** (rank/peer over a boxed `dyn Rdma + Send` end, `step`/`req` counters, the boxed REQ_TOKENS prompt, the local `stop`, the `failed` bit held as the raw `*const AtomicBool` upstream holds, the 30 s tick limit) — **`reach`** (the acquire spin with the 50 µs backoff past 100_000 spins, the stop/bye/failure exits, the bounded tick limit), **`hello`** (`write2_signal` the identity, read the peer's, both Macs refuse a mismatch), **`agree`** (rank 0's stop decision at the parity word, rank 1 reads and acks before the word is reused; a skipped step refused), **`send_request`/`send_command`** (the 64-byte head + the tokens' region + the flag's step; kind 0 or an over-long region refused), **`wait_command`** (copy out, ack, a skipped flag refused), **`reply`/`reply_value`/`wait_reply_value`/`wait_reply_optional`/`wait_reply`** (the 64-bit payload published before the REPLY signal), **`wait_request`** (a command in a request's place refused), and **`bye`**. The ticks are `mach_absolute_time` on macOS (the engine.rs:168 citation; the non-mac build ticks in nanos since the first call — the limit's scale is self-consistent, and the macOS build is the product's target). The fake-transport **tests** ride `fabric::fake`'s immediate-mode cluster (upstream's `fabric.fake.Cluster`): the seven upstream walks — the halves' tiling table, hello's both-ranks refusal (rank 1's Control moved into its thread whole, where upstream shares the pointer), the early cancels (rank 0 three requests cancelled at their first step then one running three; rank 1 held back 200 ms; nothing overwritten or skipped; the goodbye ends rank 1's wait), the lane commands and requests in order with each word intact (a command where a request was due refused; kind 0 refused), a skipped request or step refused (the window's words poked at the peer's offsets), a dead link or a local close ending a wait at once, and the disk replies' full 64-bit value under the matching command sequence. A bug found in the port's own test harness: the `Pair`'s failed bit must live behind a stable address before the Controls take their pointers (upstream's `gpa.create(Pair)`; the port's `Box<Pair>` — a stack local moved into the struct dangled and the dead-link wait spun to its tick limit instead of failing at once). Gate: glm 41 / 0 (34 before), clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-twenty-first tranche — the exactness suite over the lanes Engine)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/backend_test.zig` | 238 | `crates/cluster/src/backend.rs` (engine_tests) | Exactness across the cluster on the toy model — drafted == plain, shared == solo, the same bits at 1, 2, 3 and 4 nodes: the **`serve`** walk (the Oracle drafter — one node's own decode, wrong every fifth position so rollbacks happen — the lanes `Config` from the test's Model (exact width 16, the window costs, the drafts 4), the `Engine` over the Leader as Backend and the FixedClock, the streams Box'd and leaked-prompts added, the steps until every stream drains), and the **`row_bits`** walk (slot 0's next row's logits alone, beside slot 1's window and slot 2's prompt chunk, at 1 or 4 nodes — the u32 bit-cast comparison). Tests: upstream's five — the drafted rounds committing the model's own decode (greedy and the rounds' count shape), the one/two/four-node token equality with two streams sharing rounds (greedy + the 0.8-temperature sampling), a row's logits the same bits alone/beside-others/at-1-or-4 (and the naive control DIFFERING across node counts — the exactness contract's raison d'être), the same rounds over the fabric's one-sided channel emitting what the memory exchange's four emit, by-streams/split-sums/two-sided the same bits at 1-4 nodes and the same tokens at 4, and every expert split by intermediate columns the same bits at 1-4 nodes. A bug found and fixed by the tests: the toy experts' walk indexed the partial-sum buffer by the GROUP ID where upstream indexes by the enumerate counter (the group's rank in the rank's owned list) — the two differ exactly when a rank owns groups past its first, which is every split beyond rank 0. Gate: cluster 65 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-twentieth tranche — the exactness walk's decode)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/backend_test.zig` (the decode walk) | (part) | `crates/cluster/src/backend.rs` tests | One node feeding `history` and drawing `n` tokens one at a time — the model's own decode (upstream backend_test.zig:33 decode): the 1-node cluster, the prompt rows with the last sampled, the per-token runs and draws, the Oracle drafter's wrong-every-fifth rule beside it. The remaining engine-driven exactness suite (drafted-vs-plain through the lanes Engine, the shared-vs-solo bit walks, the fabric/two-sided/split-expert variants at 1-4 nodes) is the remaining tranche: the Leader's Backend impl, the toy Cluster and the Oracle are in place; the lanes Engine's init/add_stream/step wiring is what's left. Gate: cluster 59 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-seventeenth tranche — the in-process toy cluster and the lanes backend)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/backend.zig` | 273 | `crates/cluster/src/backend.rs` | The lanes backend for a cluster — the leader plans each round and broadcasts it; every rank runs its shard of every row: the **`Shard`**/**`Drafter`** traits (upstream's vtables), **`follow`** (the follower's loop: the broadcast decoded, the keeps/releases applied, the round's forward, the stop), and the **`Leader`** implementing the lanes crate's `Backend` trait (the lanes fake's established stream-pointer keying): `prefill` (the slot assigned, the prompt's rows run, the last logits kept), `first`/`queue` (the position gates, the drawn handles), `read`, `verify` (the windows' rows built with the drafts copied out, the position gates, the draws at the keyed positions, the histories extended), `keep` (the chain paths' truncation and the keeps broadcast with the next round), `draft` (the guess from the history head or the verify's rows, the held resize, the drafter's walk through the taken-and-returned held vec — the port's borrow split where Zig's pointers alias), `release` (the broadcast release), `draw` (the greedy lowest-largest, the sampled rows through the engine's keyed choose), `stop`/`run`/`send` (the command encoded with the pending keeps broadcast, then this rank's shard). |
| `cluster/toy_cluster.zig` | 118 | `crates/cluster/src/toy_cluster.rs` | In-process toy clusters for tests: the **`Variant`** flags (naive, split sums, by streams, the fabric's channel, Thunderbolt's two-sided, split experts), the toy rank's `Shard` impl, **`Cluster::new`** — the weights box leaked for the process life so the ranks borrow 'static (upstream's allocator-backed pointers; the test-only shape cited), the memory exchange's ends, the fabric variant's links over the Arc'd cluster's leaked endpoints, the two-sided variant's paired links, the follower threads running the backend's follow walk over their taken ends (the whole `Follower` moved into each thread — the disjoint-capture split of its raw-pointer field would bypass the Send contract), and the leader over rank 0's raw-pointer shard. The exactness tests (backend_test.zig) run over this cluster through the lanes Engine — committed in the two-hundred-twenty-first tranche. Gates: cluster 58 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-sixteenth tranche — the cluster file's model planning)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/cli_model.zig` | 106 | `crates/cluster/src/cli_model.rs` | A cluster file's model planned over its nodes: **`Source`** (the runner, live-vs-declared probes, the pre-download shape and Hub file list paths), **`inventories`** (probed over the runner, or the declared chip/memory/gpu_limit with the M3 Ultra's 80 cores), the **`table`** (the model folder's config + checkpoint on this host, or the pre-download estimate: glm_moe_dsa from its config alone, kimi_linear with the Hub file list, anything else refused), **`plan_model`** (the MLA split candidates — the file's, or admission's heads/streams pair when the shape has MLA layers; the expert candidates 0 and 1 when auto; every plan's needs; admission's best by fit then round cost; the chosen flag), **`summary`** (the admission line: the expert spread, the MLA split and who chose it, the max streams at context, the max context at streams, the prompt rows a round). Gate: cluster 58 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-fifteenth tranche — the control step)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/launch.zig` (+ launch_test.zig) | 176+100 | `crates/cluster/src/launch.rs` | The control step over key-only ssh — read-only probes, `cluster init`, starting `tensorfold node`, never the data plane: the **`Runner`** trait (tests swap in the fake), the **`Saved`** fake (probe output from DIR/NAME/<tool>.txt, launches appended to the log), **`ssh_argv`** (key-only: `-i`, IdentitiesOnly, BatchMode, ConnectTimeout 15, the one-hop ProxyCommand through the jump host, user@address), **`MAC_PROBES`** (the read-only tools), **`inventory`** (the probes over ssh or /bin/sh -c locally, the ibv_devinfo failure tolerated, the declared chip/memory/gpu_limit overrides), **`discover`** (every node's inventory, the cables resolved to node names both ways), **`node_command`** (the cluster.json base64'd into the detached nohup command — the port's own standard-alphabet encoder), **`launch`** (every model node but the leader, the dry run, the started-prefix check), **`write_json`** (the file's exact shape, parse-back ready). Tests: upstream's three — the jump-host ssh argv with no password prompt, the discover of four Macs with their cables and memory and the parse-back of the written file, and the serve's starts/failure report/dry-run-no-calls. Gate: cluster 61 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-fourteenth tranche — the bring-up simulation)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/bringup.zig` | 69 | `crates/cluster/src/bringup.rs` | Bringing a cluster up: **`Report`** (the nodes, the leader, the epoch, the plan digest, the simulated milliseconds from the first hello to agreement), **`simulate`** — every node in this process on the in-memory network cabled as the inventories' edges say: the memberships step at 10 ms against the 30 s ceiling, the settled views (every node, the full count) trigger the plan digest's set, and agreement (every node's `agreed`) returns the report; never settled is NeverSettled, settled-but-never-agreed NeverAgreed. Test: upstream's — four fake Studios in a mesh settling and agreeing under 2 s with the lowest id leading, and the split pair never settling. Gate: cluster 56 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-thirteenth tranche — cluster.json)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/config.zig` (+ config_test.zig) | 326+120 | `crates/cluster/src/config.rs` | cluster.json (schema tensorfold-cluster/1): **`Ssh`**/**`Port`**/**`Node`**/**`Drafter`**/**`Model`** (path-for-node over the per-node overrides, the planner's options with the drafter's bytes and head), **`Config`** (find, model), **`Problems`** (the "path: message" list so `cluster check` prints them all at once), **`parse`** (the schema and transport gates — MCDMA direct memory access only, no TCP — the ssh object, the nodes' names/backends/ports (auto or a list), the models' paths (one or per node), the parallel degrees (1-256 or auto), the mode, the drafter, the context/streams/rows/chunk/mla/vision/margin, the nodeless models defaulting to every node), **`validate`** (the name rule, the addresses, the duplicate names, the one-hop vias, the ports' peers, and per model: the node references, the disaggregated prefill/decode exclusivity, the tensor×pipeline = nodes gate, the divides gates, the expert-divides-tensor gate, and the backend-mix refusal — Metal and CUDA kernels give different bits, so each backend rides its own pipeline stage). Tests: upstream's — the worked example (Metal TP4×EP4 converged, the auto layouts, the Spark prefilling for a Mac, the drafter's bytes and context, the per-node GLM paths), the 13-case broken-file table naming every problem, and the explicit layout planning exactly like auto (the same digest). Gate: cluster 55 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-twelfth tranche — the toy model's ranks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/toy.zig` | 332 | `crates/cluster/src/toy.rs` | A small model split by heads (tensor parallel) and expert groups (expert parallel) for the cluster's exactness tests: **`Dims`** (the defaults as `Default`), **`Weights`** (the block-scaled fills — magnitudes vary by head and expert so a different summation order shows up in the bits; the port's splitmix stand-in for the prng), **`Rank`** — the shard's head/group/vocab/slice ranges from the equal-weight partitions, the control flags (`naive`, `split_sums`, `by_streams`, `split_experts`), the per-slot caches (the port's owned HashMap of Vecs), **`forward`** (the layer walk: the rmsnorms, the attention by heads through the canonical tree or by streams through the owned rows and gather, the MoE's experts — whole experts by groups or every expert split by intermediate columns — then the sum), **`attend`** (the cache append at the row's index, the causal softmax over its slot, the output projection), **`experts`** (the router's top-k with the softmax weights over the picked order, the group's owned experts or the slices' columns), **`sum`** (all_reduce, or reduce-scatter + all-gather, or the naive rank-order control), and the logits' gather at the leader. The weight reads and the cache mutation ride split borrows where Zig's pointers alias freely. Gate: cluster 52 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-eleventh tranche — the cluster on the fabric's links)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/fabric_link.zig` | 258 | `crates/cluster/src/fabric_link.rs` | The cluster on lead/zig-fabric's links: **`Layout`** (the channel's words, the pipes' page-aligned block, the total over every rank pair — the port inlines the channel and pipe byte formulas where the fabric's ride generic types), **`Link`** — one rank's plumbing over one fabric endpoint (upstream hands each Pipe/Channel a copy of the endpoint pointer; the port carries the same shape through the erased-pointer pattern): the exchange walk over the channel's window (post every peer's chunk + flag, the lockstep wait against the deadline, the stale gate, the slot's copy out), the barrier's words (`post` signalling the peer or storing the local word, `load` through the endpoint's local), the transport (pipes per direction with the two-slot credit — `room` reads the out pipe's credit word in the rank's own window at pipe(me, peer) + 16, the backlog for credit-blocked sends flushed on recv, the in pipes' flag-sequence walk with the stale gate and the credit's release signalled to the sender's window at pipe(peer, me) + 16, the links listing from the endpoint's kinds), and **`TwoSided`** — Thunderbolt's SENDs-only shape (steps on the data link through the sendrecv Exchange built over the data link's raw address — the box living beside it, freed in the Drop — the membership on the control link's send/next/release). Gates: cluster 52 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-tenth tranche — the Metal load sink)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/metal_sink.zig` | 84 | `crates/cluster/src/metal_sink.rs` | Loading into Metal: every mapped range becomes a no-copy buffer in one residency set; a tensor is (buffer, offset). **`Placed`**, the **`Sink`** — `new` (the residency set when the OS has them, macOS 15+, through the metal crate's `residency_set` from the T176-era device surface), the loader's `Sink` impl (`run` wrapping each mapped view in a `buffer_no_copy` over the shared + untracked resource options, added to the set), **`commit`** (the set's commit + request-residency before the first round), **`find`** (the buffer and byte offset where a file's byte lives), and the placements' list for the engine's tensor binding. Test: upstream's — two expert tensors' image loaded through the loader, the mapped range becoming a no-copy buffer whose bytes read back the fill (4), the un-loaded tensor's start finding nothing, and the residency set holding one buffer. (The test runs even during the machine's MTLCompilerService outage — buffer creation is runtime Metal, not shader compilation.) Gate: cluster 51 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-ninth tranche — the shard pulls over the links)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/pull.zig` (+ pull_test.zig) | 133+69 | `crates/cluster/src/pull.rs` | Shard pulls over the cluster's links — a pull names a file range, the holder answers with the bytes and their SHA-256: **`Status`**, **`OVERHEAD`** (the header + id + status + digest), and the **`Agent`** — the serving half (`handle` matching the pull and chunk kinds; `serve` reading the file's range into the reply, the status missing/failed gates, the chunk's digest, the reply addressed back through the link) and the pulling half (`pull_chunk` — the request over the small buffer, each source in turn until one holds the file, the want registered with the loader's buffer, the pump's steps delivering the chunk into the want through the agent's own sink, the 10,000-spin ceiling). The re-entrancy upstream's pointers carry — the pump steps the membership with the agent itself as sink while the pull waits — rides the port's erased-pointer pattern (the Sim owns the memberships, transports and the pump; the agents point into them; the want rides a Cell with the caller's buffer as a raw slice). The wire's `Out` gained the `at`/`skip`/`from` cursor reads the serve walk needs (upstream's o.at indexing). Test: upstream's — two nodes on the fake net, the shard-less node pulling its 90 KB range through the 32 KiB chunks (3 serves), the loaded bytes verified against the image, the membership settled first. Gate: cluster 50 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-eighth tranche — the rank's loader)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/loader.zig` (+ loader_test.zig) | 240+155 | `crates/cluster/src/loader.rs` | A rank's tensors onto its GPU — local files mapped zero-copy, missing ranges pulled from a peer, sizes and SHA-256 checked: **`Range`**, **`needs`** (a column split's own rows at the slice's byte window, everything else whole — sorted by file then offset, adjacent ranges merged), the **`Source`**/**`Sink`**/**`Progress`** traits (upstream's ctx pointers), **`Report`** (local vs pulled files, the pulled bytes, the mapped bytes, the hashed files, and the mappings that must outlive the model — the port's memmap2 maps riding Drop where upstream's release munmaps), **`Options`** (the 64 MiB pull chunk, the verify flag), **`load`** (per file: the complete-and-not-sparse check, the whole-file hash once per size+mtime sidecar, the pull of what the ranges sidecar says is missing with each chunk's SHA-256 checked against the peer's, the ranges log appended, then the one read-only mmap over the page-aligned length with each range's page-aligned span handed to the sink — upstream's `alignForward(size, page)` mmap, the aligned tail reading as zeros). Tests: upstream's three — each rank's merged sorted ranges with the column-row windows and the equal totals, the local files mapped zero-copy and hashed exactly once with the wrong-manifest refusal, and the missing shard pulled chunk-by-chunk through the corrupting peer's HashMismatch refusal then not re-pulled after a restart (the ranges sidecar's memory). Gate: cluster 49 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-seventh tranche — admission)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/admission.zig` (+ admission_test's first two walks) | 112+144 | `crates/cluster/src/admission.rs` | Admission for converged rounds: **`fits_at`** (every rank's need with the swapped streams/context caches against its GPU limit — the port clones the Plan, the owned Vecs making upstream's shallow copy a clone), **`max_streams`**/**`max_context`** (the binary searches over the fits gate, the 16-rank stream ceiling and the config's context ceiling), **`Candidate`** and **`best`** (the fitting candidate with the fastest round, else the first), **`Limits`**, **`chunk_rows`** (the +share budget's prompt rows in 16s), **`Pending`**/**`compose`** (every decode row first, then prompt rows oldest prompt first within the chunk and the row limits, the sample flag on each prompt's last token). Tests: upstream's first two — the 128-stream fits at 8k either way and at 32k only by streams (K3 and GLM-5.3), the max-streams/max-context bounds, the heads-vs-streams best pick (and the expert-split pick at three candidates), the chunk range; the row-composition walk with the decode-first/prompt-oldest order, the chunk and row limits, and the leftover counts. The toy-cluster joining walk (admission_test's third) rides the toy tranches. Gates: cluster 46 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-sixth tranche — the status tables)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/status.zig` | 120 | `crates/cluster/src/status.rs` | What `tensorfold cluster status` and `check` print: **`nodes`** (the inventory table with the wired-limit asterisk and the totals row), **`links`** (each cable's ends, devices, rate, kind, up/down, and the graph's shape), **`placement`** (the layout line with the plan digest, one row per rank — the weights by category, the kv+state, the other, the total against the limit, the verdict — and the budget's refusal lines), **`costs`** (the round costs at 1 to 128 decode rows, the event-wake comparison, the prompt chunk, the compute-bound marker, the tok/s), **`progress`** (each member's state, phase and load progress as the membership gossips them, the leader and the settled flag). A deviation, cited: upstream's test asserts the tables contain "node-d" while its studio fixture names the nodes studio1..4 — the port asserts on the fixture's name (studio4), with the NO-verdict absence, the prompt row and the 128-row row checked as upstream does. Gate: cluster 44 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-fifth tranche — the round's cost model and its collectives)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/traffic.zig` | 133 | `crates/cluster/src/traffic.rs` | A converged round's collectives: **`Link`** (the write latency, the GPU-host handoff, the payload rate — `from` the fabric's measured tables through const construction), the **`TB5_POLLED`** (the fabric's 3.5 µs one way with the polled receive ring, gate Q3 unverified) and **`TB5_EVENT`** (the shared-event wake, 90-115 µs on the M5) links, **`MAX_WRITE`** (4,095 packets of 4 KiB — a message past it goes in pieces), **`Traffic`** (the steps, the busiest link's bytes, the rank's sent bytes, the largest write, the milliseconds, the reduce-scatter count) with **`add`** (the pieces' fixed cost plus the payload time) and **`all_reduce`** (one-shot vs reduce-scatter + all-gather, whichever is faster, the exact sum both ways), **`Shape`**, and **`round`** — stage by stage: every layer's attention exchange (the MLA-streams' own-rows all-gather, else the exact all-reduce), the latent MoE's column and fp32 walks, then the stage hops, the leader's logits, and the descriptor. |
| `cluster/cost.zig` (+ cost_test.zig) | 203+96 | `crates/cluster/src/cost.rs` | A converged round's cost on the slowest rank: **`Efficiency`** (the 0.8 memory / 0.6 compute fractions, the 0.5 ms host), **`Round`** (rows, streams, context, the prompt chunk and its seen context), **`Cost`** (the dense/expert/cache bytes and milliseconds, the FLOPs, the compute time, the comm traffic, the host, the total — `memory_ms` and `tokens_per_second`), **`tail`** (the binomial PMF in log space) behind **`expected_max`** (E[max over the EP blocks] of the distinct experts a block reads), **`picked`** (the uniform-routing chance), **`gflops`** (the Metal cores' 128×2×1.4, the CUDA flat 100k), **`attention`** (the per-kind cache bytes and attention FLOPs: the MLA's latent+indexer reads and the head-partitioned per-token work, the GQA's shared-cache reads, the linear's state read-back), and **`round`** — per stage the slowest rank wins (the dense weights less experts/embed/vision/draft, the experts deduplicated through expected-max over the EP blocks, the two-below roofline), then the comm and the host. Tests: upstream's in-file picked/expected-max table, plus cost_test's two simulation walks — the K3 rates at 32/64/128 streams rising with dedup with the polled-vs-event gap, the distinct experts at 1 vs 128 rows (0.85×896 vs <17), the 20× expert bytes, the chunk's compute-bound round; the GLM-5.3-vs-K3 read-rate ratios (1.8× at one token, 1.3× at 32), the 32k-context 128-stream fit only by streams (the attention bytes' 3× gap); and traffic's own walk — the 93×2 reduce-scatters under polled vs none under event wakes, the exact step counts, the MAX_WRITE piece ceiling, and the streams split's smaller round. The fixtures shared through plan's test-only `testing` module (upstream's plan_test.zig pub fns). Gates: cluster 43 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-fourth tranche — the placement planner and the budget)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/plan.zig` (+ plan_test.zig) | 274+126 | `crates/cluster/src/plan.rs` | The placement planner: **`Mode`**/**`Layout`**/**`LatentIn`**/**`MlaSplit`**/**`Options`** (the defaults as `Default` — slices 8, groups 8, the latent column split, MLA by heads, the drafter's head reads), **`Kind`** (replicate/column/row/expert/single/skip, the u3 discriminants), **`Place`** (the stage, the EP block owner, the single's rank), **`Stage`** (the layer range, the rank span, the canon slices and expert groups), **`Plan`** (`stream_owner` for the streams split, `stage_of_rank`, `bytes_on` — the per-kind share arithmetic over the slices and the EP blocks), **`share`**, **`resolve`** (the degrees' defaults, the product gate), **`plan`** (the slices/groups power-of-two gates, the stage build: per-stage layer bytes against the stage weight, `split_layers` — the greedy running-sum walk with the stage floor — the slices and expert groups partitioned by the nodes' weights), **`place_of`** (the role table: the vision skip, the draft single, the experts' group owner, the latent column choice, the streams replicate for MLA, the column/row gates on the split dimension and the slice multiple), and **`digest_of`** (the incremental Wyhash over the layout, the option discriminants, the node ids, the stages' ranges, and the canonically ordered placements — file then offset — so tensor order never matters). **`budget.zig`** (153 lines) lands beside it: the **`Category`** mapping, **`Need`** (the per-category weights, the KV and state caches, the activations, the drafter), **`needs`**, **`caches`** (the MLA latent and indexer keys all-streams-by-heads or own-stream-by-streams, the GQA and linear shares), **`buffers`** (the round windows and the leader's logits), **`fits`**/**`all_fit`**/**`refusal`** (the exact wired-limit raise line, or why none can help), **`gb`**. A deviation, cited: upstream's own test asserts the refusal names "node-d" while its studio fixture names the nodes studio1..4 — an inconsistency in the upstream suite as shipped; the port asserts on the name its fixture produces (studio4), everything else upstream's exactly. Tests: upstream's three — the default plan's tensor 4 × expert 4 with a quarter of every expert byte, the fit by default, the digest's determinism across option-equivalent layouts and SHUFFLED tensor tables (the splitmix stand-in for the prng) and its change with slices 16; the four-pipeline-stage coverage of all 93 layers with the embed/head placement asymmetry and the expert-split-four-ways equality; and the wired-limit refusal's exact raise, the 128 GiB nodes' no-possible refusals, and the BadLayout/BadSlices refusals. Gates: cluster 39 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-third tranche — the pre-landing tensor tables)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/estimate.zig` | 298 | `crates/cluster/src/estimate.rs` | A checkpoint's tensor table from its config and the Hub's file list, so a cluster can be planned before the weights land: **`manifest`** (the `name<TAB>size<TAB>sha256` lines, the sorted non-safetensors skips, the 64-hex digests), the **`Builder`** (the per-file start offsets behind the rough 110-byte-per-entry header estimate, the in-layer name formatting, the FP8 matrix-and-scales pairs at one scale per 128×128 block — DeepSeek's `weight_scale_inv`), the attention tables **`kda`** (Kimi Linear's KDA: the full-rank q/k/v/f, the g_a/g_b gate pair, the per-head conv1ds, A_log/dt_bias, the o_norm, the o_proj) and **`mla`** (the q_a/q_b low-rank pair, the kv_a-with-mqa, the kv_b, the o_proj, the output gate), **`moe`** (the router, the shared experts, the latent in/out/norm, and every routed expert's packed-u8 + u8-scale + i64-shape triple at the latent width and the quant group), **`kimi`** (layer L is file L; the vision files become filler tensors saturating to the file's size), **`glm`** (GLM-5.3's FP8 layers with the DSA indexer, one file per layer plus MTP and the top), **`file_bytes`** (the per-file table sums against the real sizes). Tests: upstream's — GLM-5.3's table at 753.8 B parameters / ~756 GB in FP8 with the exact routed-expert byte count and 80 files, the K3 table matching every shard size to within its header (the experts at 92 × 896 × (3 × 5,849,088 + 48)), the TF_K3_DIR-gated real file list (96 files, 1.561 TB, every header under 0.01%), plus the port's manifest walk and the short-file-list refusal. Gates: cluster 36 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-second tranche — the round's data plane and its in-process ranks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/exchange.zig` | 294 | `crates/cluster/src/exchange.rs` | The data plane a round uses: upstream's ctx-pointer **`Exchange`** becomes the port's trait (rank/size/exchange — chunks[p] to rank p, theirs back; the step's views become the port's owned copies, the sendrecv tranche's established reading), **`Mem`** — in-process ranks on threads (each send copies into the receiver's slot for the step's PARITY, then sets a flag word; the waits spin with the 1024-step yields against the 20 s default; the port's Arc'd shared state with per-slot Mutexes keeps the src-writes/dst-reads sound where upstream shares one allocation, the flags staying atomics under release/acquire), and the exact collectives over the one step — **`barrier`** (empty chunks), **`broadcast`** (the root's bytes on every rank, the port returning the copy), **`gather`** (every rank's chunk at the root), **`all_reduce`**/**`reduce_scatter`** (the covering intervals' partial sums encoded per rank — `encode_parts`' 4 + n×(8 + floats×4) message — decoded and run through canon's tree so every rank holds the SAME BITS; the scatter's column blocks through the equal-weight partition), **`all_gather`** (the reduced columns assembled into rows × width), **`gather_rows`** (each rank's rows assembled by the owner table). Tests: upstream's — the solo rank's reduce as the bitwise reference, then four threads reducing/scattering/gathering to the same bits, the broadcast's round descriptor, the gather's 321 at the root, and the barrier. Gates: cluster 31 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundred-first tranche — the cluster's wiring)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/topology.zig` | 167 | `crates/cluster/src/topology.rs` | The cluster's wiring from every node's ports: **`Edge`** (node/port indices both ends, the min of the two ends' rates, the kind, both up), **`edges`** — every cable whose two ends both report it (a port's peer GID equals the other node's port GID, and the reverse peer points back — the mutual handshake, upstream topology.zig:17), **`Shape`** (single/pair/chain/ring/star/mesh/partial/split) and **`shape`** (the up edges' graph over the fixed 64-rank grid: a split when disconnected, a mesh when every pair, a ring when every degree is 2 with pairs = n, a chain at n-1 pairs with degree ≤ 2, a star at n-1 pairs with the hub), **`pair_gbps`** (the total up bandwidth between two nodes), and the test-side `wired` (the fake Macs' inventories from the probe fixtures' rendered tool text). Tests: upstream's two — four Macs with six cables forming a mesh (and three cables a chain or a star, a cut a split, the pair shape, the 80 Gb/s pair bandwidth), and the TF_CLUSTER_PROBES-gated real-probe identity (four M3 Ultras, 512 GiB, 80 cores, six ports each, a full mesh at 80 Gb/s). Gates: cluster 30 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, two-hundredth tranche — the hardware probers and their fixtures)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/probe.zig` | 302 | `crates/cluster/src/probe.rs` | An inventory from macOS's own tools: **`sysctl`** (the hw/vm/iogpu/machdep keys), **`displays`** (the GPU's chip and cores), **`thunderbolt`** (every Thunderbolt/USB4 bus with its own domain UUID and the connected host's), **`devinfo`** (each verbs device's transport, port state, GID[0], the max_mr_size/max_qp/max_msg limits, the atomics gate, the gbps from width×speed), **`df_available`** (the mounted row's Available column), the **`uuid`**/**`gid`** notations (the dashed hex and the IPv6-compressed forms into 16 bytes), the shared **`split`**/**`int`** line helpers, and **`inventory`** — the ports joining their Thunderbolt bus by GID[0] == the bus's domain UUID, the id the Wyhash over the buses' domain UUIDs (or the name's when no bus shows), the gpu_limit through the node's wired-limit rule. Tests: upstream's three — the sysctl/displays/df reads, both notations' parity with the refusals, and the Thunderbolt buses and verbs devices joining into ports with their peers (the 80 Gb/s up port's peer GID, the 450+ GiB limit, the 819 GB/s chip). |
| `cluster/probe_fixtures.zig` | 147 | `crates/cluster/src/probe_fixtures.rs` | Synthetic tool output in the exact formats macOS 27 prints: the fixed SYSCTL_A/DISPLAYS/DF texts, THUNDERBOLT_A (the connected bus with the far host's domain UUID, the unconnected one at "Up to"), DEVINFO_A (two Thunderbolt hcas, one down, the 0xfa0000 MR limit), the `texts` bundle, **`Cable`** and **`render`** (the per-node Thunderbolt and ibv_devinfo text wired by cables — the domain UUIDs derived from the node and bus numbers), **`write_hosts`** (saved-probe folders for fake hosts), and **`MESH4`** (every pair of four hosts once, on buses 1-3). The gates: cluster 28 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, one-hundred-ninety-ninth tranche — the membership's gossip)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/membership.zig` (+ its test file) | 411+138 | `crates/cluster/src/membership.rs` | Who is in the cluster: hellos and heartbeats over the RDMA links, gossip for nodes further away, one leader, agreed views. **`State`**/**`Phase`**/**`Config`** (the timers' defaults as `Default`), **`Entry`** (the gossip line: id, incarnation, counter, epoch, digest, plan, state, phase, the load progress in basis points — the wire put/get through the control wire), **`Member`** (the inventory, the known flag, the heard time, the route — the next hop toward it — and the want backoff), **`Event`**, the unhandled-kind **sink as `&mut dyn FnMut`** (upstream's ctx pointer), and the **`Membership`** walk: `step` (the receive buffer sized to the transport's limit beside the 64 KiB out and 4 KiB small buffers — the port's take-and-restore so the buffer rides beside the walk's borrows; the beat due at `beat_ns`; the ageing; the view's recompute), `link_states` (a link's drop clears the peer, the greeting and every member's route through it), `receive` (the relay for others — `set_hops` in place, the max_hops gate, the route via the member — and the kinds: hello, beat's entries, leave's incarnation gate, want, inventory, else the sink), `on_hello` (the incarnation bump rejoins, the greeting reply once per peer-incarnation), **`merge`** (the gossip rules: a higher incarnation wins, gone beats drop, a rising counter refreshes, a suspicion of SELF bumps the incarnation for refutation), `hello`/`beat` (the member count, own entry first, hello instead of the beat to an ungreeted peer, the wants for unknown alive members through relays), `send_inventory`, `age` (the suspect then dead timers), **`recompute`** (the sorted ids' Wyhash digest over the "VIEW" seed, the leader the lowest id, the leader bumping the epoch when the digest changes, the follower adopting the leader's epoch), `settled`/`agreed`/`set_plan`/`set_progress`/`inventories` (copied out where upstream's views live until the next step), `leave`. The walks ride index-based member access where upstream mutates through pointers. Tests: upstream's six simulation walks over the fake net — the four-node mesh joining and electing the lowest id with agreed inventories and plan digests, the crashed leader suspected then dropped into a new epoch with the Dead event, the leave's instant drop and the new-incarnation rejoin, the cut cable killing no one (news through the other nodes), the chain's gossip learning far ends through relays with their inventories, and the wrongly-dead node's higher-incarnation refutation. Gates: cluster 25 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, one-hundred-ninety-eighth tranche — the checkpoint as the planner sees it)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/checkpoint.zig` | 260 | `crates/cluster/src/checkpoint.rs` | A safetensors checkpoint as the planner sees it: **`DType`** with the header's name table and byte widths, **`Tensor`** (the owned name, the file index, the ABSOLUTE start offset, the byte count, the shape up to max_rank 4, the role class), **`File`** (the Hub's SHA-256 when the manifest gives it), **`Checkpoint`** (`bytes`, `file_index`). **`parse_header`** — the u64 length then JSON (serde_json, the established note): the `__metadata__` skip, the dtype/offset/shape gates, the absolute starts (8 + n + begin) against the 64-bit ceilings (`end > u64::MAX - 8 - n` refuses before the shape walk), the SATURATING shape product against the byte count (a zero dimension anywhere still gives 0; a wrapped product refuses as Inconsistent), the roles' classify per tensor. **`parse_index`** (the weight_map to a HashMap — upstream's insertion-ordered map only feeds a sort), **`load`** (the index or the single model.safetensors, the names sorted, the headers only — 8 + n bytes read, the 1 GiB header ceiling), **`image`** (the in-memory safetensors file for tests and fixtures, the tensors laid out in the given order). A correction found by the tests: the port's first `uint` read big sizes through i64 only — 2^63-element shapes (legal shape entries upstream's std.json hands over as number strings) now read through the u64 range first, in the checkpoint and the model config alike. Tests: upstream's three — the header's absolute ranges/dtypes/shapes/roles with the oversized length refusal, the seven-case overflow table (the wrapped counts, the start offsets at the last byte that fits, the zero-dimension empties), and the index's mapping. Gates: cluster 19 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, one-hundred-ninety-seventh tranche — the fake net's in-memory cables)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/fake_net.zig` | 190 | `crates/cluster/src/fake_net.rs` | In-memory cables between in-process nodes, with cuts and crashes — no sockets, one FIFO per receiving node. Upstream's ctx-pointer endpoints become the port's **`Endpoint`** holding the net by its Arc behind one Mutex (upstream's single-threaded test walk; the port's Mutex makes the shared state sound), the messages the port's owned Vecs. **`Net`** — `init` (no cable plugged anywhere), `cable` (both ends' far entries), `set_cut` (both ends see it down), `kill` (the crash drops everything queued and reads down at both ends), `revive`, `up` (a far end, no cut, both alive), `transport`, the sent counter, the 4 MiB message ceiling. The endpoint's `send` (TooLarge past the ceiling, LinkDown for an unknown port or a down link), `recv` (the FIFO's head copied into the caller's buffer — the port's take is upstream's free-after-copy — None on the drained queue or an over-long message), `links` (the plugged ports with their up state), `limit`. Test: upstream's — the in-order delivery with the received link's id, the un-plugged port's LinkDown, the links listing, the cut and its mend, the kill dropping the queued message. Gates: cluster 16 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, one-hundred-ninety-sixth tranche — the control plane's link layer and wire)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/transport.zig` | 48 | `crates/cluster/src/transport.rs` | What the control plane needs from a link layer — ordered messages per RDMA link, each link's state, never TCP: `LinkId`, the 16-link ceiling, the `TransportError` (LinkDown/TooLarge), **`Link`** (the state line: id, up, the inventory's kind, gbps), **`Received`**, and upstream's ctx-pointer `Transport` as the port's trait (`send` — one link's messages arrive in order or not at all; `recv` — the next message from any link copied into the caller's buffer; `links`; `limit` — the mailbox payload's ceiling). MCDMA implements it with one mailbox pair per link direction, the tests with fake_net's queues (that tranche lands next). |
| `cluster/wire.zig` | 202 | `crates/cluster/src/wire.rs` | The cluster's control messages — a 40-byte little-endian header (magic TFCL, version, kind, sender, addressee, CRC-32) and kind bodies. The **`Kind`** set with upstream's non-exhaustive `_` as the port's `Other(u16)` (unknown kinds still round-trip), **`Header`** (the addressee 0 meaning whoever is at the other end of the link, never relayed), the `WireError` set, **`Out`**/**`In`** (the little-endian appends and bounds-checked reads over the fixed buffer — the port's `LeInt` trait over upstream's comptime T), **`pack_header`**/**`open`** (the magic-and-version gate as Foreign, the length gate as Short, the CRC over the body only — the fabric's crc32, the same polynomial upstream's std.hash.Crc32 carries), **`set_hops`** (the relayed message's hop re-stamp in place), and the **inventory body** (`put_inventory`/`get_inventory` — the names at their fixed 32 bytes, the backend and port kinds' gates, the port ceiling, the byte-exact field order). A correction found by the tests: the port's first `finish` packed the header through a `try_into` write that never landed — the header now builds locally and copies over the first 40 bytes, byte-for-byte as upstream's pointer write does. Tests: upstream's two — the headers' magic/length/CRC refusals (the flipped body byte, the truncated tail, the foreign magic) and the inventory's round trip with the NoRoom refusal on a tiny buffer. Gates: cluster 15 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, one-hundred-ninety-fifth tranche — the round codec, the canonical reductions, the round barrier)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/round.zig` | 107 | `crates/cluster/src/round.rs` | What the leader broadcasts each round: **`Row`** (feed a token into a slot's cache at an index; sample rows come back as logits), **`Keep`** (a slot's rollback length), **`Kind`** (round/release/stop), **`Command`** (the port's owned Vecs where upstream slices an arena) with `sampled`, and the byte-exact codec — **`encode`** (kind byte, number, three counts, keeps at 8, releases at 4, rows at 13 with the sample byte last) and **`decode`** (the short-prefix refusal, the unknown kind's corruption, the exact-length gate). Test: upstream's round-trip with the truncation and kind-byte refusals. |
| `cluster/canon.zig` | 165 | `crates/cluster/src/canon.rs` | The cluster's exact reductions: a fixed binary tree over S slices with any contiguous split of the slices over ranks. **`Range`**, **`partition`** (largest remainder in u128, ties to the lower rank with the zero-weight stepping rule, contiguous in rank order — the 256-rank ceiling as the arrays' bound), **`cover`** (the maximal aligned dyadic intervals, smallest offset first — the port's floor-pow2 and lowbit walk), **`Part`**, the tree's **`eval`**/**`reduce`**/**`subtree`**/**`local`** (the Parts borrow the scratch, upstream's arena slices, through the lifetime-annotated split walk), **`owner`** (the caller guarantees the slice is owned, the port's panic carries the slice). Test: upstream's three — the partitions following the weights (the zero-weight rank, the 3-rank uneven split, the 16-rank spread), the covers' alignment, and the exactness contract: every split of the slices over any number of ranks gives the SAME BITS where a plain left-to-right sum does not (the port's splitmix stand-in for the prng, the bit-cast comparisons). |
| `cluster/barrier.zig` | 176 | `crates/cluster/src/barrier.rs` | The round barrier: each rank writes its finished round into a word at every peer (one-sided, no remote atomics; RC order lands the word after the data). Upstream's ctx-pointer **`Words`** becomes the port's trait (rank/size/post/load), and **`Lockstep`** — `arrive` (post to every peer), **`wait`** (the monotonic words' spin with the 256-step yields against the 10 s default deadline), **`may_write`** (before writing parity r % 2's buffers, everyone is done with r - 2), **`late`** (the not-arrived ranks for the membership's suspicion and the status page). The test fake **`MemWords`** rides the port's Arc'd words where upstream shares one allocation through pointers (`endpoint` hands each rank its `MemEnd`). Tests: upstream's two — the four-rank drift contract (the worst lag stays ≤ 2 while the host runs a round ahead, the splitmix stand-in for the per-rank spin counts, the scoped threads) and the silent rank's PeerTimeout with the late list naming rank 2. Gates: cluster 13 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, one-hundred-ninety-fourth tranche — the cluster crate's leaves: the inventories, the model shapes, the roles)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cluster/node.zig` | 159 | `crates/cluster/src/node.rs` | A node's inventory and the cluster's totals — the new **`crates/cluster`** crate opens here (upstream `zig/src/cluster/`, self-contained over fabric and core; the workspace gains its member). `NodeId`, `GIB`, the `Backend`, the inventory's own `LinkKind` (tb5/cx5/cx7 — the fabric's rides rdma.rs), the `Gid` bytes, **`Name`** — the fixed 32-byte string so an inventory holds no pointers and travels as bytes — `Port` and **`Inventory`** (max_ports 8, `port_by_gid`), **`default_gpu_limit`** (macOS's fit-to-107.5-GiB-on-128-GiB rule with the saturating subtraction keeping small memories at two thirds), `gpu_limit_for` (the wired-limit setting), **`bandwidth_of`** (the chip table: the Ultras' 819/800, the Maxes, the GB10, the RTX lines), **`id_from`** (the stable Wyhash of the platform UUID over the "TFNODE" seed, never zero — the core crate's wyhash, the server tranche's module), `Totals`/`totals`. Tests: upstream's two — the default limits on the measured 128/256 GiB Macs and two thirds on small ones, the 491_520 MB wired setting, the names/ports/bandwidth/totals walk and the distinct non-zero ids. |
| `cluster/model.zig` | 272 | `crates/cluster/src/model.rs` | A model's shape from its config.json (text_config when nested): the **`Shape`** of the planner and the memory budgets — the attention kinds per layer (`kinds: [Attention; 256]`, the gqa default), `kind`/`moe`/`count`, **`kv_per_token`** (the mla latent+rope, the gqa heads×dim, linear's zero), `index_per_token` (the DSA indexer's keys beside the latent cache), `attended` (all tokens or the indexer's top-k), **`state_per_stream`** (the linear layers' fp32 per-head state plus the conv tails, the saturating kernel). **`from_config`** — the JSON reading rides serde_json (the established reference-implementation note where upstream hand-rolls std.json): the text_config nesting, the DeepSeek/Kimi/GLM field names with their aliases (`num_experts`/`n_routed_experts`, `num_experts_per_token`/`num_experts_per_tok`, `n_shared_experts`), the linear_attn_config's kda_layers marking their slots, the quantization config's deep config_groups path and the weight_block_size override, fp8's bits — every field defaulting as upstream's. The **`k3()`**/**`glm53()`** literals (Kimi K3's 93 layers with 69 KDA and 24 MLA, latent experts at 3584; GLM-5.3's 78 MLA layers with the 2,048-token indexer). Tests: upstream's two literal walks plus the port's config-parse walk (text_config, kda marking, fp8's group, the broken configs refusing) and the TF_K3_DIR-gated real-config identity. |
| `cluster/roles.zig` | 151 | `crates/cluster/src/roles.rs` | What each tensor is for, from its name: **`Role`** (embed/head/final_norm/norm, the attention column/row/replicate trio, router, the shared and dense column/row pairs, the latent trio, expert, vision, draft, other), **`Class`**, **`split`** (how a role's bytes divide over a tensor-parallel group), and **`classify`** — the DeepSeek/Kimi/GLM naming walk: the layers.N prefix with the vision/mtp exemptions, the attention prefixes (self_attn/attn/linear_attn/mixer) with the o_proj/out_proj rows, the indexer and the `_a_proj`/kv_a/latent norms as attn_rep, the experts and shared experts, the router gates, the mlp column/row pairs and the latent in/out/norm, the top-level embed/head/norm/vision/draft. Test: upstream's 26-name table over all three families plus the split mapping. Gates: cluster 7 / 0, fabric 58 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, one-hundred-ninety-third tranche — the first-party MCDMA transport)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/mcdma_abi.zig` | 52 | `crates/fabric/src/mcdma_abi.rs` | First-party libmcdma-fabric ABI 1, loaded only from an explicit absolute library path — no install-path or loader-search fallback, the caller supplying the inspected user-directory library (upstream mcdma_abi.zig:37 open: the absolute-path gate as InvalidPath, every Api symbol by its exact `mcdma_fabric_` name, the ABI's check, the three optional symbols — `write_signal`, `connect_links`, `max_links` — when present). The opaque `Context`/`Peer`, `PROGRESS_THREAD`, `THUNDERBOLT`, `WS_ROOM` (the room the library takes just before a write-and-signal's local bytes), and the ten entry points behind named signature aliases; upstream's explicit close as the port's Drop, and `Send`/`Sync` on the Library (the handle is a process-wide reference, the entry points serve concurrent contexts as the connect threads do). Test: the missing-library and relative-path refusals and the constants. |
| `fabric/mcdma.zig` | 374 | `crates/fabric/src/mcdma.rs` | Registered windows over first-party MCDMA: one progress context per port, staged sources held through flush. **`Link`**/**`Config`** (the timeouts' defaults as `Default`), **`member_count`** — the physical-member validation before anything opens (the bond devices through verbs' `device_parts`, the via split, the per-member port tables' non-zero/uniqueness, the 65536 ceilings; upstream mcdma.zig:16). The **`Endpoint`** — `create` (the config gates, the NeedNLinkLibrary checks against the library's max_links/connect_links, one 16 KiB-aligned zeroed allocation, the contexts opened, one connect thread per port over the disjoint ports — upstream's threads over the same `*Endpoint` as the port's scoped threads — then the thunderbolt-kind and window-length checks, the errdefer as the close-ports-and-dealloc on error), `deinit` (the caller stops GPU access first; the peers disconnect before the contexts close, the memory freed, the library riding the Drop), `write_signal_from` (the zero-length rule, the ws_room bounds, the one-message walk), and the **Rdma trait** — `write` (the local copy with memmove's order, the staging ring per peer: the fence-first-when-wrapping post at 64-byte strides), `write2` (both parts back to back, or separate posts past the staging bytes), `signal` (the local release store, the posted signal), `write2_signal` (staged after the library's room, or the two walks when too large or to self), `fetch_add` (AccessDenied — the library has no atomic add), `read` (own rank only), `flush` (every pending port against the deadline), `link` (local or tb5), `set_deadline`; the walks ride the port's `Walk` struct over the disjoint field borrows (upstream mutates through the one `*Endpoint`), the port locks with the deadline spin (the checked clock's failure shape has no case in the port's monotonic read), and the status codes map 2/6/7 to AccessDenied/Timeout/OutOfBounds. `Region` = `Endpoint`. Tests: upstream's member-count table (the four-member bond, the N-link port lists, the duplicate/zero/oversized refusals) plus the config gates refusing before anything opens. Gates: fabric 58 / 0, clippy clean (lib and tests) — **the fabric crate is complete: all 25 upstream files**; the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, one-hundred-ninety-second tranche — the queue pair and the verbs-backed two-sided link)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/verbs_qp.zig` | 225 | `crates/fabric/src/verbs_qp.rs` | One verbs queue pair on one port: **`Endpoint<'v>`** — the resolved API's handle, context, PD, send/receive CQs and the QP, with the packet-slot ring (`sizes: [u32; 4096]`, the PSN from the QP number's golden-ratio mix, upstream verbs_qp.zig:76), `open` (device, PD, the CQs, a QP of `kind` in RESET — the port's explicit teardown mirrors upstream's errdefer chain), `sibling` (a second QP sharing the context and PD, owner false — one context per device: two contexts' queues can cross), `close` (explicit as upstream's; a sibling shares the PD and context, so no Drop), `info` (the connect info: QPN, PSN, LID, GID, index), `register`/`deregister` (local write + remote write; Rust marks the raw MR/context derefs `unsafe` with `# Safety` contracts where upstream's Zig takes the pointers bare), **`connect`** (RESET → INIT → RTR → RTS, the RC-only ACK timers and zero outstanding reads, the address vector's GID-or-LID route through `Route`), **`post_send`** (the send queue holds PACKETS, not requests — a SEND of n bytes takes ceil(n/4096) of `depth` slots, the reap-until-free wait against its 10 s deadline, the per-post packet accounting by wr_id), `send`/`write` (immediate data as WR_RDMA_WRITE_IMM), `receive`, `reap_sends` (the duplicates/coalesced accounting over the 32-completion batches), `drain` (an empty SEND never completes), `received`, `in_order` (the optional query, None when the library cannot say). The provider's ops table rides `pub(crate)` context/receive-queue fields as upstream's verbs_link.zig:62 accesses them directly. No in-file test upstream (hardware); the port's test pins the constants and the PSN arithmetic. |
| `fabric/verbs_link.zig` | 166 | `crates/fabric/src/verbs_link.rs` | The two-sided link over verbs: per peer a UC queue pair and a ring of one-packet receives a message fills in order. **`Region`** — memory registered as one MR (the port's erased-pointer base and length, the caller's memory outliving as the MR pins it; upstream's aligned slice), **`Ring`** — the one-packet receives posted in ring order (upstream's `*vqp.Endpoint` self-reference as the port's documented raw pointer; `pump` folds landed packets into whole messages — a full packet with status `more` continues in the next receive, the last has status 0; `next` returns the contiguous message or copies a wrapped one to the stage; `release` hands the slots back in ring order), **`Peer`** — SEND `bytes` + the 0xA5 trailer through the registered send buffer (a full buffer drains and wraps; the head advances 64-aligned), and **`Fabric`** — the port's `sendrecv::Link` over the peers' slot list (None for itself, NoSuchRank past the size; `next` copies out past the trailer, the port's ownership where upstream returns a view valid until release; `flush` drains every peer). No in-file test upstream (hardware); the port's test pins the packet/trailer/capacity shapes and the peer lookup's refusals. Gates: fabric 55 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, one-hundred-ninety-first tranche — the verbs ABI and the dlopen'd system library)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/verbs_abi.zig` | 304 | `crates/fabric/src/verbs_abi.rs` | The verbs ABI (rdma-core's verbs.h, which Apple's SDK ships for librdma): every struct `#[repr(C)]` with the header's exact fields — `Device`, `Qp`/`Cq`/`Context` with the provider's ops table (`ContextOps`, the header's exact holes), `Pd`, `Mr`, the `Gid` union's raw/routed views, `PortAttr`, `DeviceAttr`, the QP attribute set, `Sge`, `SendWr`/`RecvWr`/`Wc`, `GidEntry` — and every constant (states, opcodes, masks). The provider's pthread objects ride the platform's opaque sizes (`PthreadMutexT`/`PthreadCondT`: 64/48 bytes on macOS, 40/48 on Linux). Upstream's pinned-layout test becomes compile-time assertions (`const _: () = assert!(...)` for every size and offset of upstream verbs_abi.zig:266's table, cfg'd to macOS as the table's comment pins arm64 macOS) plus the runtime form the gate names. |
| `fabric/verbs.zig` | 209 | `crates/fabric/src/verbs.rs` | The system's verbs library by dlopen, every entry point resolved by name: `device_parts` (bond order, the duplicate/empty/oversized refusals, upstream verbs.zig:10 — the port's parts borrow the caller's text, the consumer only counts), `DEFAULT_PATH` (macOS's /usr/lib/librdma.dylib, Linux's libibverbs.so.1), the **`Api`** of 18 required entry points behind named type aliases, and the two optional ones (`_ibv_query_gid_ex`, `ibv_query_qp_data_in_order`, upstream verbs.zig:51-52). **`Verbs`** — `open` (the words tranche's dlopen walk: the caller's path or the platform default, every symbol by exact name, the errdefer as the match-and-dlclose, upstream's explicit close as the port's Drop with the probe's null handle closing nothing), `device_names` (the list walked to its null terminator, the names as owned Strings where upstream prints into the caller's writer), `open_device` (the list freed before returning, as verbs allows once opened), `port`/`device`/`gid`/`usable_gid`/`gid_type` (Rust marks the raw-context derefs `unsafe` with `# Safety` contracts where upstream's Zig takes the pointer bare; the GID scan skips zero entries and prefers the IPv6 link-local fe80::/10 over an IP meeting address), `status_text`. Tests: upstream's bond-list refusals, the GID-scan probe (upstream's `undefined` Verbs as the port's probe constructor over a stub API), and the TF_FABRIC_VERBS=1-gated smoke — which on this Mac opens the REAL system library from the dyld shared cache, resolves all 18 symbols by name, and walks the (empty) device list. Gates: fabric 53 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, one-hundred-ninetieth tranche — the mailbox as a view, and the daemons' fake link)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/mailbox.zig` (refactor) | — | `crates/fabric/src/mailbox.rs` | **Correction to the one-hundred-eighty-fifth tranche's memory shape:** upstream's `Mailbox` is a VIEW (`mem: []align(page) u8` — mailbox.zig:27-28) — `fromMemory` adopts the caller's slice, `allocFake` returns the allocation and the CALLER munmaps it (mailbox.zig:34, 204-210). The port's owning Vec was its own invention and blocked the link_fake, whose mailboxes and endpoint walks must share the windows' bytes. The port now holds the base and length (`ptr`/`len`): `from_memory(&mut [u8])` views the caller's memory (the caller's memory outlives the Mailbox, upstream's slice contract), `alloc_fake(req, rep) -> Vec<u8>` returns the fake's memory for the caller to own, the payload areas and word cells read through the base with the bounds asserted, and `unsafe impl Send` carries the view across the walks' threads as upstream's `*Mailbox` does. The Client and Service walks are unchanged; the three tests reshape to caller-owned memory. The shm_open surface (openConnect/openListen/mapFd/close — mailbox.zig:43-91) lands with the daemon tranche, as documented. |
| `fabric/link_fake.zig` | 99 | `crates/fabric/src/link_fake.rs` | Both mcdma-rpcd daemons of one link, played over the fake fabric — rank 0 the connect end, rank 1 the listen end: **`Link`** — the Arc'd fake cluster with both windows of `req + rep` bytes and the sizes words written as the daemons make them (upstream link_fake.zig:19 init), `mbox` (upstream's `box` — from_memory over the window, the sizes word this link's own so the gate cannot refuse; upstream's catch unreachable), the windows' stable bases (the port's shape — the fake cluster's Vec buffers never move after init, the documented invariant behind `window_memory`), `up`/`down` (HELLO and READY's cleared words, the new generation, link up; the drop), **`step`** — one pass of both daemons' loops: the request word's payload copied over and signalled, the staged reply passed straight through (direct: the payload written and the done word signalled at the connect end) or by the ready-word handshake (the connect end's read lands the reply bytes and stores its done word), each stage keeping its last-seen sequence, false when the link is down or nothing moved, **`run`** (until `stop`, a failed pass ends the daemon). Upstream has no in-file test; the port adds the integration walks: a full client call riding both daemons on a thread (direct and the ready-word handshake), the service's request, the reply through the staged/done words, and the down link's LinkDown refusals with the stalled step. Gates: fabric 49 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, one-hundred-eighty-ninth tranche — the two-sided links and their in-process fake)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/sendrecv.zig` | 114 | `crates/fabric/src/sendrecv.rs` | Two-sided links as Apple's Thunderbolt RDMA runs every request: upstream's ptr-plus-vtable **`Link`** becomes the port's trait (`rank`/`size`/`send`/`next`/`release`/`flush`), and the messages' "valid until released" views become ownership — the mailbox tranche's established reading — with the discipline intact: a message's slot is freed only by `release`. **`Exchange`** — the lockstep steps: `post` (the Outstanding refusal while the last step stands, the held releases, `chunks[p]` sent to each rank p — the piece destined for p, upstream sendrecv.zig:61 — the own chunk kept), `complete` (the per-peer wait against the 10 s default deadline as `PeerTimeout`, the held flag, the flush), `exchange`, `ranks`, `my_rank`; the size assert rides `collective::MAX_RANKS`. No in-file test upstream; the port tests it through the fake below. |
| `fabric/sendrecv_fake.zig` | 156 | `crates/fabric/src/sendrecv_fake.rs` | N ranks' two-sided links in one process, ordered messages per pair, pairs delivered in random interleavings: upstream's ctx-pointer `Endpoint` becomes the port's `Endpoint` over the shared state's Arc (the spin mutex becomes std's `Mutex`; the port's `Queue` is upstream's `Box` — a reserved word). **`Cluster`** — `init` (immediate or queued), `link` (the rank's endpoint), `deliver_one` (a random non-empty pair's oldest message, the splitmix64 stand-in for upstream's DefaultPrng keeping the interleaving deterministic), `drain`, `pump` (deliver until `stop`, then drain), the peak box depth. The endpoint's `send` (NoSuchRank past the size, the copy in flight or landed), `next` (the copy out), `release` (the Protocol refusal with nothing held), `flush` (the sent/delivered counts spin). Tests: upstream's — order per pair, empties included, stays until released, the release's Protocol refusal — plus the Exchange's two-direction walk (destination-indexed chunks, the held releases on the next post, the Outstanding refusal), the queued cluster's pair-order delivery through the pump with the flush counts, the silent peer's PeerTimeout, and the unknown rank's refusal. Also a hygiene correction in `crates/fabric/src/words.rs`: the closure inside `unsafe fn symbols` and the transmutes/ABI call now carry their own `unsafe` blocks (Rust 2024's `unsafe_op_in_unsafe_fn` — a closure does not inherit the context); the build is warning-free beyond the standing `block v0.1.6` transitive note. Gates: fabric 46 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, one-hundred-eighty-eighth tranche — the daemon registration)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/registration.zig` | 188 | `crates/fabric/src/registration.rs` | A service's registration with its listen daemon ("MODE poll") and the daemons' STATUS lines, protocol 1: **`Registration`** — the only socket the fabric opens, a local Unix socket, never TCP; `attach` (MCDMA_RPCD_SOCKET, else /tmp/mcdma-rpcd.NAME.sock, the name through layout's `valid_name`; a refused handshake closes the socket before the error returns), `handshake` (MODE poll out, the one-line answer: OK, ERR busy, anything else Refused), `alive` (a zero-time poll — anything readable is BYE or a closed socket), upstream's explicit `close` (registration.zig:43) as the port's manual close, no Drop. The platform calls mirror upstream's `std.c` line for line as the port's `unsafe extern` block (socket/connect/write/read/poll/close/pipe; sun_path 104 bytes on macOS, 108 on Linux, as the platform struct carries). **`socket_path`** (the env honoured as mcdma-rpcd does, the port's owned String where upstream prints into the caller's buffer), **`Peer`** and **`parse_peer`** ("PEER NAME up|down calls N failures N MiB N key=value ..." from either daemon — any malformed word refuses the line, the port's owned Strings where upstream slices, upstream registration.zig:115). Tests: upstream's two — the handshake over pipe pairs (the MODE poll's exact bytes read back, OK's liveness then BYE's end, the Busy and Refused answers) and the STATUS lines of both daemons, 1.0.0 and 2.0.0 (the ignored host key, service attached/none, via/port/link, and the two refusals). Gates: fabric 41 / 0, clippy clean (lib and tests); the full-workspace gate stays the documented pending checkpoint (the machine's MTLCompilerService outage). |

## Ported (Phase 3, one-hundred-eighty-seventh tranche — the costs and the remote prefill source)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/cost.zig` | 85 | `crates/fabric/src/cost.rs` | What each fabric primitive costs per link kind: **`Source`** (documented/measured/probed/assumed), **`Link`** (latency, bandwidth, the node ceiling where links share a bottleneck) with the four published constants — MCDMA's CX5 tables both directions, the M3-Ultra Thunderbolt 5 measurements, the same-node unified-memory copy (upstream cost.zig:20-25), **`Handoff`** with the event/polled/no handoff constants (upstream cost.zig:35-39), **`Primitive`** and **`Shape`** (upstream's field defaults as the port's `Default`), **`estimate_ns`** — the same closed form: the wire time over the mesh-or-star shape, the node ceiling's max, the handoff's sync, and the all-reduce's local partial read (upstream cost.zig:53 estimateNs) — and **`round_ns`** (a lane round's steps × one call). Test: upstream's — growth with bytes, the event handoff's exact 110 µs, the shared bottleneck capping fan-out, and 186 rounds scaling to 1e-9 relative. |
| `fabric/prefill_source.zig` | 123 | `crates/fabric/src/prefill_source.rs` | Where a stream's prompt state comes from: **`Provenance`** and `cacheable` (a remote prefix never counts as the engine's own exact state), **`Offer`**, **`Policy`** (the whole-chunks- only prefix leaving a local tail, upstream cost of the arithmetic at prefill_source.zig:28 upto), the upstream ctx-pointer vtables as the port's traits — **`StateSink`** (put/commit/abort), **`PrefillSource`** (`offer` + the fill contract: the required `fill_attempt` is the vtable's walk, the provided `fill` aborts the sink on any error, upstream's catch centralized at prefill_source.zig:59-64), **`Trigger`** — and **`Remote`**: one handoff at a time per link, `offer` refusing while busy or poisoned (upstream offerFn), the fill walk's handoff id (8 `getentropy` bytes, upstream prefill_source.zig:7's extern, then the little-endian counter), the trigger's start, the decoder's pull through a bridge sink (upstream's pass, prefill_source.zig:107), and the exactness refusal — a manifest whose producer drew its first token (`first_token != 0`, prefill_source.zig:109) refuses as PartialPrefix and aborts the sink. Tests: upstream's Policy table, plus the port's walks over the producer's responder — the offer's whole chunk, the trigger registering the export under the id it receives (as a real producer's prefill would), the pull into the sink, the commit, busy cleared; a trigger failure aborting the sink; a `first_token` of 2 (a legal multiple of the block size, past the open's row-alignment gate) still refusing; a poisoned client leaving the whole prompt to the backend. Gates: fabric 39 / 0, clippy clean (lib and tests). The full-workspace gate is a pending checkpoint: the machine's MTLCompilerService stopped accepting connections mid-session (the Metal/GPU test binaries fail even alone; system service lookups fail too) — a reboot restores it, per the agreed direction. |

## Ported (Phase 3, one-hundred-eighty-sixth tranche — the words' dlopen'd library)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/words.zig` | 175 | `crates/fabric/src/words.rs` | Now the whole file, all three shapes: **`Words`** — the vtable every walk takes (`ptr` rides each call; the port's walks hold atomic cells, so the word rides as a reference and the C boundary casts, upstream words.zig:11-24's `*u64` bare pointers), `store`/`wait` (wait until the sequence equals, or is non-zero and differs; 0 at the timeout). **`Native`** — the library's release/acquire rules in this process (words.zig:53/57 nativeStore/nativeWait; the port's walks call the associated functions directly, as the mailbox tranche established), with **`native_words`** as the same rules as a vtable (words.zig:51 native — ptr null). **`Library`** — libmcdma-rpc by dlopen (the port's own `unsafe extern` dlopen/dlsym/dlclose where upstream uses `std.DynLib`): `open` (explicit path, else MCDMA_RPC_LIBRARY — a set, non-empty env path is opened *alone*, its refusal not falling through to the prefix, words.zig:95-98 — the draft's fall-through was a misread, fixed against the source — else the install prefix, where a candidate's LibraryUnavailable skips only that shape, words.zig:99-103), `open_path` (the three required symbols in order, then the ABI's check — MissingSymbol outranks WrongAbi — every refusal past the dlopen closes first, upstream's errdefer as the port's match-and-dlclose, words.zig:106-122), the Metal functions looked up only on a Mac (words.zig:116-120), `words()` (the vtable's ptr is the Library itself and lib_store/lib_wait cast it back — words.zig:128-157; the Library must keep its address, upstream's `*Library` contract, the host wiring boxes it), `metal_wrap` (the contents must be the memory's own pointer; a failed wrap releases the buffer), `metal_release` (Rust marks the raw-pointer deref `unsafe` with a `# Safety` contract where upstream's Zig takes the pointer bare), upstream's explicit `close` as the port's `Drop` (words.zig:124). Tests: upstream's two (the native sequence rule — also against the native vtable — and the missing-library refusal), plus a fake libmcdma-rpc **compiled at test time** with cc implementing the exact C ABI of words.zig:69-74 — the vtable walk through a real loaded library, the WrongAbi refusal (abi 2), the MissingSymbol refusal (store omitted), the absent Metal functions reporting None, and the env/prefix walk. Gates: fabric 33 / 0, clippy clean (lib and tests). |

## Ported (Phase 3, one-hundred-eighty-fifth tranche — the fabric's mailbox)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/mailbox.zig` | 271 | `crates/fabric/src/mailbox.rs` | One mcdma-rpcd mailbox (protocol 1): **`Mailbox`** — the request half and the reply half over the shared memory (the port's owned Vec where upstream mmaps; the daemon's `shm_open` mapping lands with its tranche), `from_memory` (the sizes word's gate: whole 4 MiB segments, the pair inside the memory), **`alloc_fake`** (the sizes word written as a daemon writes it), the payload areas, and the word cells (the atomic reads/writes over the mailbox's bytes, the upstream discipline cited; the mutable cell rides the dlopen tranche). **`Client`** — the connect end's one-call-at-a-time walk: init's gates (the link up with a generation, no orphaned request), `call` (the poison on every failure but the producer's refusal, the sequence's ceiling, the liveness checks between the payload write and the word's publish), `await_reply` (the done word's wait in the library's 50 µs spin steps within 5 ms slices against the deadline, the refused/over-large replies). **`Service`** — the listen end's walks: init skips the request an earlier service left (the last sequence read once), `next` (the not-equal wait, the size gate, the payload copied out — upstream's valid-until-reply contract as the port's copy), `reply_area`, `publish` (the staged word). Tests: the three upstream walks — the halves from the sizes word (and a sizes word past the memory refusing), the client's link-down/orphaned-request refusals with the seq resume at 4, and the service's skip-then-stage walk (the alias through raw pointers, the single-service discipline). |

Gates: Mac fabric 28 / 0, clippy clean (lib and tests).

## Ported (Phase 3, one-hundred-eighty-fourth tranche — the fabric's collectives)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/collective.zig` | 258 | `crates/fabric/src/collective.rs` | Lockstep collectives over one-sided writes: **`Channel`** (per step parity, one flag word and one slot per sender; `bytes` the window's page-multiple size, `post` the chunks to each rank with the flag words, `complete` the wait for every rank's flag with the views cut to the flags' lengths — the own chunk rides the channel, the peers' views alias the registered window), **`exchange`** (post then complete), **`barrier`** (the empty chunks' exchange), **`broadcast`** (the leader's plan to every rank, returned as this rank sees it), **`all_reduce`** (fp32 sums in rank order — out = ((p0+p1)+p2)+… rounded once, the same bits on every rank at any row count), **`reduce`**/**`load`**/**`store`**/**`to_bf16`** (the fp32/bf16 element walks, NaN staying a quiet NaN), **`all_to_all`**, **`gather`** (every rank's chunk to the root), **`Pipe`** (one pipeline direction: a flag per slot, a credit word the receiver returns, two slots; send's credit wait, recv's held view, release), and **`bulk`** (the pieces' writes then the done flag). The port's lockstep tests post both sides then complete both (the exchange is lockstep — one side's complete waits for the other's post), riding the fake fabric's immediate mode: the channel's exchange, the broadcast's plan arriving as scratch[root], the barrier, the all-reduce's identical bits ([1.0,2.0]+[0.5,−1.0] = [1.5,1.0]), the gather's root-side and non-root views, the pipe's send/recv/release, and the bulk's pieces+done flag. A test bug found on the way: the out[p] semantics are "what p sent here" (rank 0 sees rank 1's chunks[0]) — the first assertions had the ranks' chunks swapped. |

Gates: Mac fabric 25 / 0, clippy clean (lib and tests; the modulo walks moved to `is_multiple_of`).

## Ported (Phase 3, one-hundred-eighty-first tranche — the fabric's pair walk)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/packet.zig:80-197` | 118 | `crates/fabric/src/packet.rs` (the `Peer` half) | One peer pair's typed packet walk over the transport: **`Peer`** over the Rdma trait by value (the ctx pointer gone into `&mut E`), `init`'s gates (the engine's ranks match the layout's, the peer is one of them but not us, the window carries the whole layout), **`snapshot`** (the counters and the peer's flags), **`send`/`stage`** (the rank/rank gates, the capacity, the carried credit = our received steps, the credit window's spin against the deadline, the `write2_signal` with the flag's `step << 32 | bytes` word), **`receive`** (the flag's sequence walk with the stale gate and the wait-gap's largest clock read, the held view aliasing the registered window until release), **`release`/`unhold`/`unhold_quiet`** (the credit's signal, or the quiet ride on our next frame), the producer's and decoder's aliases (**`post`/`wait`/`done`/`fence`**), **`Snapshot`**, and **`Link`** (the producer's type alias). Tests: the two-rank walk over the fake fabric — the first frame's send/receive/release (the held view's Outstanding, the payload's bytes), the second frame's carried credit, and the fences. |

Gates: Mac fabric 13 / 0, clippy clean (lib and tests).

## Ported (Phase 3, one-hundred-seventy-eighth tranche — the fabric's frames and packets)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/frames.zig` | 66 | `crates/fabric/src/frames.rs` | The handoff's page rows: **`plan`** (export.py's plan_frames — each layer's rows in order, as many whole rows a frame as the capacity holds; a row wider than it refuses), **`Source`** — a cache tensor in host-visible memory and its exported block rows, with `frame_bytes` and **`gather`** (`index_select(block_dim, rows[start..start+count]).contiguous()`, block rows along any dimension, C-contiguous, an out-of-range row refusing). Tests: both upstream tests — the two-layer split (5 rows then 2, capacity 250: frames of 2/2/1 and 2) with the too-wide refusal, and the gather's exact bytes (rows 3,1 over a [2,4,3] tensor, then row 1 alone). |
| `fabric/packet.zig:1-125` | 125 | `crates/fabric/src/packet.rs` | The typed full-span packets' data half: **`Frame`** (version/kind/dtype/source/destination/round/rows/columns/planes/credit) with **`payload_bytes`** (rows×columns×planes×width, overflow refusing), **`encode`** (the 64-byte `TFP1` header: version, header bytes, kind, dtype, ranks, rows, columns, planes, round, payload bytes, credit), **`decode`** (the magic, the version, the header bytes, the tail's zeros, the kind/dtype ranges, both byte counts against the payload), **`Layout`** (ranks in aligned strides — 64 words, two 64-aligned slots each, the stride 16 KiB-aligned; `base`/`slot`/`slot_bytes` — the double buffer's step & 1). The `Peer`/RDMA walks (stage/send/receive/credit) ride the transport tranche. Tests: the upstream header round-trip (the whole-span gate, the wrong version, the dirty tail, the credit's ride) and the layout's aligned-stride arithmetic (the double buffers' alternation, the rank gates). |

Gates: Mac fabric 7 / 0, clippy clean.

## Ported (Phase 3, one-hundred-seventy-seventh tranche — the fabric's protocol layers)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `metal/ane.zig` | 276 | `crates/metal/src/ane.rs` (macOS-gated) | The private AppleNeuralEngine runtime's experiments: **`available`** (:22 — the dlopen'd framework, the `_ANEInMemoryModel` class, `_ANEDeviceInfo hasANE`, checked once), **`Surface`** (:56 — `IOSurfaceCreate` under the six keys, `buffer_no_copy` over the same pages through the crate's `Device`, the `_ANEIOSurfaceObject` wrap; the fp16 values read and written as bits), **`conv`** (:82) and **`mlp_slice`** (:128) — the MIL program generators (y = W x as a 1×1 convolution; gate/up = W1 x, silu(gate)·u, y = W2 h), **`Blob`** (:98 — the fp16 weight file: the 64-byte header, per tensor the 64-byte header and its 64-aligned data), **`Program`** (:160 — the in-memory descriptor, the compile unless cached, the load, the dir strip upstream does; the port's `init_with` keeps the strip as a probe switch), **`Request`** (:215 — the evaluate call). Upstream's dynamic `objc.msg` sends become the module's sends over the objc crate with runtime class lookups (`objc_getClass` — the private classes are not compile-time names); upstream's native f16 slices become **`f16_bits`/`f32_of`**, the port's bit conversions beside affine4's bf16 helpers. Tests: the upstream 1×1 convolution walk (fp32 sums of the fp16 inputs) and the compile-version probe (ios18→15 × both init shapes), **both reporting and skipping gracefully**: the private runtime's in-memory compile refuses on this macOS (27.0) across every MIL version and both shapes — `_ANECompiler : ANECCompile() FAILED`, and with the dir kept `verifyBundleAtPath: invalid model` — the experiments were written against macOS 15/16's runtime, and the surface ports faithfully for when the runtime's path returns. A null-err deref in the error walk found and fixed on the way. |

Gates: Mac metal 11 / 0, clippy clean (lib and tests; one pre-existing pipeline lint fixed on the way).

## Ported (Phase 2, one-hundred-seventy-fifth tranche — the source census closed)

A whole-tree walk of upstream's 516 Zig files against this map leaves
every file either ported, covered by a reference crate, or named to its
phase. The census entries:

| Upstream | Lines | Status |
|---|---|---|
| `core/template/{eval,lexer,pyjson,unicode_data,…}` (14 modules) | ~4.6K | Covered — `crates/core/src/template.rs` over minijinja (ADR-015), documented at the Phase 1 tranche. |
| `core/tokenizer/{model,steps,regex,unicode,tiktoken,unicode_data}` | ~7K | Covered by the `tokenizers` crate (ADR-003); Phase 1b's gate decided the pinned checkpoints render identically. |
| `qwen27/gdn_library.zig` | 2 | Covered — a re-export of `core_delta.Kernels`; the port's GDN kernels live in `crates/qwen27/src/glue_gpu.rs` and `gpu_weights.rs`. |
| `native/qwen27_lane_decode.zig` | 79 | Covered — the serial host's drafted decode. Upstream's `Decode` hands the prompt pass and rounds to the shared lane core when `TF_QWEN27_COPIES=1`; the port's `Qwen27Driver::decode_chunk` rides `session.rs` (plain) and `dflash/draft.rs` (drafted) through the serial host's `decode_chunk` slot. |
| `src/glm_disk_tests.zig` | — | A test file; the port's learned-state walks carry their tests (`learned_pair.rs`, the lanes crate's imprint tests). |
| `families/flashnext/tp_host_wait.zig` + `tp.zig` | 804 | **Phase 3** — the two-Mac TP pair (the host's wait state rides `fabric.words`; the port's `tp_settings.rs` carries the settings and the engine refuses the link, its error cited). |
| `cli/{cuda_main,cuda_checks,cuda_kernel_checks,cuda_shared_checks}.zig`, `cluster/probe_fixtures.zig` | 767 | **Deferred with the CUDA gate tranche** — the Linux CUDA dev checks against the Python engine's capture (oracle weight digests and teacher-forced windows); the serving path (`serve_cuda.rs`) is ported and gated, the checks are the bring-up tooling that validated it upstream. |
| `hip/*` (16 modules: abi, admission_tests, affine, args, code_object, context, device_arch, device_arch.c, driver, launch, memory, module, runtime, runtime_tests, stream, symbols) | 1,213 | **Out of the port's target set** — upstream's AMD HIP backend (the device-arch selection, code objects, the driver ABI); the plan's Phase 2 names CUDA alone. Named here so the census is honest. |
| `cluster/*` (43 modules: admission, barrier, bringup, budget, canon, checkpoint, cli, cli_model, cluster, config, cost, estimate, exchange, fabric_link, fake_net, launch, loader, membership, metal_sink, model, node, plan, probe, pull, roles, round, status, topology, toy, toy_cluster, traffic, transport, wire) + `fabric/*` (25 modules: collective, cost, decoder, fabric, fake, frames, layout, link_fake, mailbox, manifest, mcdma, mcdma_abi, packet, prefill_source, producer, rdma, registration, sendrecv, sendrecv_fake, verbs, verbs_abi, verbs_link, verbs_qp, wire, words) | 12,476 | **Phase 3** — the two-Mac fabric and the cluster bring-up (the plan's 2-3 month estimate). The port's engines refuse the link paths with cited errors until then. |

With this, the source census is closed: nothing upstream is unaccounted
for. The map's remaining work is exactly what the phases name.

## Ported (Phase 2, one-hundred-seventy-fourth tranche — the --learn imprints)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `native/metal.zig:199-250` | — | `crates/nemotron/src/metal_host.rs` | **`learned_identity`** — the full walk returning the u64 identity: config.json and the index's bytes, **`shard_stamps`** (:217 — each safetensors file's name, size, inode and both change times, sorted by name, so a `--slide` write in place moves the identity), the MTP header (**`safetensors_header`** :243 — the 8-byte little-endian length then the JSON), the probe bits, the chunk, the head's presence, the kernels' source hash, **`os_build`** (the port's prompt_imprint carries it), and the chip name — folded under the port's SHA-256 whose first eight bytes are the identity (the established rule mapping upstream's Wyhash 0x6e45). |
| `native/metal.zig:178-188` | — | `crates/cli/src/serve.rs` | The **`--learn` wiring** in `serve_metal_nemotron`: the identity's `Imprint::open` under `--learn-dir` (default `learned-prompts`), the cap from `--learn-gib`, the **admission floor** from `--learn-min-free-gib` (:187), the store's `with_imprint` observation (:175's `store.imprint = &h.learned`) — the cache arms first and the imprint rides it; a zero-budget store carries the imprint's reads alone (upstream's order holds). The learned line prints the directory, the known count and the total of the cap (upstream's own log). The serve flag table already carried `--learn`/`--learn-dir`/`--learn-gib`/`--learn-min-free-gib` (cli.zig:96-99). The GLM host's learnedStates (:90-99 — the probe through the slots' pair exchange) lands with its host's learn tranche; its `Slots.disk` learned state rides the engine's `_learn` flag already. |

Gates: Mac native build clean, clippy clean, the cli suite 19 + 2 + 1 / 0.

## Ported (Phase 2, one-hundred-seventy-third tranche — the Flash Next host wired)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `native/flashnext_host.zig` | 489 | `crates/cli/src/serve_flashnext.rs` (`serve_metal_flashnext`, macOS-gated) + the `qwen4_exp` family gate | The bespoke single-reply host: **`FxHost`** over the leaked engine's raw pointer (the qwen27 host's bridge; Send/Sync cited on the one-worker discipline), the queue state (foreground-first inserts, the cancels list, the running/live counters), the worker's run loop (the closing drain's cancelled events), **`serve`** — the greedy gate in upstream's words, the cache's `begin_rewind` lookup (the prompt + reply inside the replay's CAP), the **callbacks** (`Out`'s prefilled/tokens/cancelled/marked as closures over the shared `RunState`: the prefill rate, the stop strings checked after each token as the lane core does, the cancel reads against the queue's ids, the cache's `keep` at the chunk ends), **`generate_from`** at depth None-or-0 (drafts on: the depth rule; off: one token a round), the result's mapping (stop/length/cancelled, the stats' rounds/drafted/accepted/min_rows/prefill_seconds), the failed walks' prefill event, and the **`FxSnaps`** cache bridge (bytes/save/restore/drop + charged/spare/trim/reuses over the snapshot pool — the pool's size/fits rides the state's eighth-more-in-32MiB steps; the `State`'s Send/Sync cited in the flashnext crate, its pool pointer the engine's leaked one). The Engine impl: submit/cancel/status (the 2 s decode rate, the live stream's counters)/memory-none/keepalive (the queue captured at open, the ticker's tiny commit). The dispatch: the window from `--context` or the checkpoint's own (`model_context`'s rule), the cache budget from `--prompt-cache-gib` (0 default here; the cache_fit spare walk lands with the counts line), the text/state/serve scaffold with the keepalive arm. |

**Golden gate: pending its checkpoint** — no qwen4_exp checkpoint exists on this machine; the branch is compile-verified, clippy-clean, and rides the tested lane-host walks. The qwen3_5 path's gates stay green (the cli suite 19 + 2 golden + 1 e2e).

Gates: Mac native build clean, clippy clean, the cli suite 19 + 2 + 1 / 0.

## Phase 2's open remainder, as the session closes

- **The golden gates for nemotron_h / glm5_next / qwen3_8 / qwen4_exp**: pending their checkpoints, per the wire-now/gate-later direction. Every branch documents this in its tranche; the qwen3_5 path — this machine's checkpoint — stays gated (workspace + golden + e2e).
- **Phase 3** stands as the plan names it: the two-Mac fabric (GLM's pair and Flash Next's marks crossing), the ANE experiments, the speculative depth work.

## Ported (Phase 2, one-hundred-seventy-second tranche — the Qwen3.8-27B serial host wired)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/serial_host.zig:54+63-64` | — | `crates/lanes/src/serial_host.rs` | The host's **`idle`** walk (the draft attach's busy gate — nothing running, queued or closing) and **`on_driver`** (the family's typed walk over its driver under the driver's lock, upstream's `h.serial.mutex.lockUncancelable` around the vtable's own members); the Driver trait gains `as_any_mut`, the family bridge's downcast escape hatch (the two impls updated). |
| `native/qwen27_host.zig:150-196` | — | `crates/qwen27/src/host.rs` | The **Engine impl** over the Qwen27Host: info (the driver's), submit (the queue owns the request's box), cancel, status, `memory` (none — the serial host's null slot), and the **keepalive** hook riding the runner's queue (:161's warm target, the queue only). **`enable_draft`** (:186 — the busy gate through `idle`, the draft's open, the pointer wired into the *worker's* driver through `on_driver`'s downcast, the host keeping the box for its drop; the previous cut attached a second driver instance the worker never saw — fixed to the upstream wiring). The serve branch **`serve_metal_qwen27`** (metal.zig:264 openQwen27): the dense check **`qwen27_engine`** (:251 — no tied embeddings and a hidden size beyond the 2B's, the root and text_config objects, an unreadable config reading true), the context gate (32,768 by default, 1..=262,144), the model's load at 128 rows, the drafter with `--drafter`/`--drafter-bits` 0-or-4 (bf16 or the prepared q4 reference) when drafts are on, and the text/state/serve scaffold with the keepalive arm. The flags `--drafter`/`--drafter-bits` join the table (cli.zig:64-65). |

**Golden gate: pending its checkpoint** — no Qwen3.8-27B (or drafter) checkpoint exists on this machine; the branch is compile-verified, clippy-clean, and rides the tested serial-host and qwen27 walks (93 lib tests). The qwen35 path's gates stay green.

Gates: Mac native build clean, clippy clean, qwen27 93 / 0, lanes 78 + 9 / 0.

## Ported (Phase 2, one-hundred-seventy-first tranche — the GLM-5.3-Flash host on Metal)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `native/glm_host.zig` | 177 | `crates/cli/src/serve.rs` (`serve_metal_glm`, macOS-gated) + `crates/glm/src/backend.rs`'s `GlmSnaps` + `slots.rs`'s `n()` + `engine.rs`'s `keepalive_queue` | The family gate gains glm5_next on macOS; the open walk: the engine loaded with the window's caches (`load_with` — a speed-up path refuses until the fabric, the engine's own ep refusal standing), the warm-up reply nobody reads (`engine::Quiet`, DEPTH 2), **`fit`** (:37 — streams whose caches fit beside the weights under the load limit; `fixed` refuses short), the slots and **`GlmBackend`** behind the lane core over `state::MAX_ROWS` rows, the wall clock, the LaneHost with **`greedy_only`** in the Info (upstream's `.greedy_only = true`), the prompt cache under `--prompt-cache-gib` over the **`GlmSnaps`** bridge (:171's vtable — the backend's own `Snapshots` impl delegated through the leaked backend's raw pointer, the Send/Sync cited on the engine-thread-only taker), the idle keepalive on the engine's queue (:125's warm target through the engine's new `keepalive_queue` — the residency set deferring with the fabric), then the text/state/serve scaffold. The learner: upstream's GLM host arms none — the engine's `_learn` load flag stands; the `--slide` learner is the nemotron host's alone. The pair's rank-1 follower thread defers with the fabric tranche (glm.mirror.follow). |

**Golden gate: pending its checkpoint** (the wire-now/gate-later direction) — no glm5_next checkpoint exists on this machine; the branch is compile-verified, clippy-clean, and rides the tested lane-host walks. The qwen35 path's gates stay green (the cli suite 19 + 2 golden + 1 e2e).

Gates: Mac native build clean, clippy clean, the cli suite 19 + 2 + 1 / 0.

## Ported (Phase 2, one-hundred-seventieth tranche — the nemotron_h host on Metal)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `native/metal.zig` | 405 | `crates/cli/src/serve.rs` (`serve_metal_nemotron`, macOS-gated) + `crates/nemotron/src/metal_host.rs` + the serve flags | The family gate gains nemotron_h on macOS; the open walk: the `--slide` linked-shard refusal in upstream's words (:136-142 through `shard_edit::linked`), the window from `--context` or the checkpoint's `max_position_embeddings` (`model_context`, the text_config-first rule of :48 `modelContext`), the model load (:147), the backend's options (capacity + MAX_LANES + 1, the chunk from `prefill_step` — 8,192 rows on an M5 or newer with 48 GiB else 2,048, `device_generation` at :54, the four-rows-a-lane batch), the timing measure with the head (:157), the lanes config over `MAX_WINDOW` rows, the **RoundClock alias** (:167's `.b = h.metal` — the port's raw-pointer alias cited: the Clock and Backend borrows meet at disjoint times within the core's step, as upstream's do), the **lone driver** (:68-79's Host.lone — `gpu_round::run` at depth 8 with the hooks adapted, the leaked backend riding a `usize`, `Cancelled` apart), the idle keepalive's warm target (:179, the queue only), the prompt cache under `--prompt-cache-gib` (:163-176 — `cache_fit::budget` over the working set minus 8 GiB capped 16 GiB, the store over the **`MetalSnaps`** bridge), the Sliding Weights learner with `--slide` (:182-190's `h.host.learner` through the T168 adapter), then the text/state/serve scaffold with the chunk-plan line and the keepalive stop. The `--slide`/`--slide-graph`/`--learn*` flags join the serve flag table (upstream cli.zig:62-99). |
| `native/metal.zig:171-176` (the snapshot vtable) | — | `crates/nemotron/src/metal_host.rs` | **`MetalSnaps`** — the lanes store's `Snapshots` face over the leaked backend: bytes/save/restore (the prompt pass restores itself, `BackendRestores`)/drop_saved through `snapshot::Cached`, the learned write/read/forget through `learned_prompts`, `writes_learned`/`reads_learned` on. The `*anyopaque` erasure becomes the erased backend pointer (Send cited, the CUDA bridge's discipline). **`learned_identity`** (:199's learnedStates walk — config, index, the probe bits, the chunk, the head's presence, the kernels' source hash, the chip name — under the port's SHA-256 rule; the `--learn` imprint's `Imprint::open` lands with its own tranche, the walk standing here for it). |

**Golden gate: pending its checkpoint** (the user's direction — wire now, gate later). No nemotron_h checkpoint exists on this machine; the branch is compile-verified, clippy-clean, and the lane-host walks it rides are tested (the lone driver's walk, the learn queue, the keepalive target, the slide learner's adapter compiled against the real backend types). The qwen35 path — the one checkpoint this machine has — stays gated: workspace tests + the golden token-for-token walk + the serve e2e, all green through this tranche.

Gates: Mac native build clean, clippy clean (lib and tests), the cli suite 19 + 2 + 1 / 0.

## Ported (Phase 2, one-hundred-sixty-ninth tranche — the lone-stream driver)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/lane_host.zig:39-40+390-429` | — | `crates/lanes/src/lane_host.rs` | **`LoneDriver`**/:324's `Lone` — the `sampled` switch and the run hook as a boxed closure over the family's backend (`LoneRun`, the serve path builds it; the host crate stays backend-agnostic), **`LoneHooks`**/:332's committed-and-yield pair (the port's callback objects, the ctx pointer gone), **`LoneFailure`** (the `error.Cancelled` apart from the words), the `lone` slot + `with_lone` (engine-thread-only runner, Mutex'd for the Sync host), the Job's `lone_prefill_sent` flag (:61), **`lone_fits`** (:390 — drafted, un-budgeted, un-guarded, call/structure/logprobs-free, sampled only when the driver says so, and nothing else waiting: one admitted, none queued or cancelled, an idle core), **`run_lone`** (:401 — the delivered count reset, the hooks built per run (the committed hook's once-only prefilled event then the sends, the yield hook's arrivals/cancels/closing question), the run, the failures' removal and finish (cancelled silently, failed with the words), the finished stream's deliver, and the hand-over through the core's `adopt` with the sends), the admission's branch (:370 — a fitting job goes to the driver, not the core), and **`lone_prefilled`** (:377's prefilled — the rate, the report, the event). |

Tests: the walk with a fake driver through a real `LaneHost` submit — the driver's token sends, the mid-stream hand-over adopts into the lane core, the core's rounds finish the reply, the finished event lands.

Gates: Mac lanes 78 + 9 / 0, clippy clean (lib and tests).

## Ported (Phase 2, one-hundred-sixty-eighth tranche — the lane host's learn hook)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/engine_api.zig:225-266` (the learn contract) | — | `crates/engine/src/learn.rs` | **`OwnedExample`/`OwnedLesson`** (the request in owned form — upstream keeps the caller's request pointer valid until done, the port copies at the queue, so the contract is ownership) with `from_borrowed`; **`Learner`** as a trait (:255's begin/step/abort — the ctx pointer gone; the sink leaves the contract: a step's report rides `LearnerStep.report`, which the host maps onto the request's sink, where upstream's adapter emits it itself), **`LearnReport`** (:26's learned/failed), **`SinkRef`** (the erased sink pointer the engine thread emits through — the copied `{ctx, event}` sink value's port form, Send/Sync cited: the caller's frame waits on the host's done), **`QueuedLesson`** (:118's queue entry). |
| `core/lane_host.zig:44-46+118-150` | — | `crates/lanes/src/lane_host.rs` | The learner slot (a Mutex'd box, the engine thread its only taker as the cache's), the lessons queue, `lesson_open`, the open lesson's sink; **`learn`** (:118 — the closing gate, `Unsupported` without a learner, the request copied, the wake); the run loop's closing branch aborts the open lesson with the close's done (:489), the idle branch steps a lesson when nothing else waits (:498 — no stream, queued request or cancel), and **`learn_step`** (:134 — begin or step, the failed begin's done consuming the lesson, moved weights dropping every kept prompt, the learned/failed events, the done with the empty message when the round ended clean); `stop` (:97) drains the queued lessons with the close's done (:104). |
| `native/nemotron_slide.zig` | 60 | `crates/nemotron/src/slide_engine.rs` | **`SlideAdapter`** — the `slide::Learner` under the erased backend pointer (`cast::<Metal<'static>>`, the trainer's encoder pattern; Send cited on the engine thread's single-stepping), `begin` mapping the owned lesson into the slide lesson, `step` carrying the report back, `abort`. The serve wiring lands with the nemotron Metal host tranche (`metal.zig:188`'s `h.host.learner = s.hook()` when --slide arms it); the qwen35 path keeps learner=None, so its learn answers `Unsupported` → the slide route's 501, exactly upstream's. |

Tests: the lane host's learn walk (a fake learner's two-step lesson through a real `LaneHost` — the learned event's fields, the empty-message done, the Unsupported refusal without a learner), beside the slide crate's own walks (T150-157) and the nemotron family's 58.

Gates: Mac lanes 78 + 8 / 0, nemotron 58 / 0, clippy clean.

## Ported (Phase 2, one-hundred-sixty-seventh tranche — the idle keepalive wired)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/engine_api.zig:281` (the keepalive slot) | — | `crates/engine/src/engine.rs` | The Engine trait's `keepalive()` returns the tick closure — `Option<Arc<dyn Fn() + Send + Sync>>` — where upstream's vtable returns the Metal `Target`; the port decouples the trait from the Metal type, and the closure IS the target the core `Keepalive` runs. |
| `core/lane_host.zig:44+116+161` | — | `crates/lanes/src/lane_host.rs` | The `keepalive_target` slot beside the cache/memory handles, the `with_keepalive` builder (upstream's native hosts set `h.host.keepalive_target = …`), and the Engine impl's `keepalive` (upstream `keepaliveFn`: the family's queue as a target, when it set one). |
| `native/qwen35.zig:57-58` | — | `crates/cli/src/serve.rs` | The qwen35 serve path builds the warm target — `tensorfold_metal::keepalive::Target { queue, sets: vec![] }` from the model's queue (this family holds no residency sets, exactly upstream's `.{ .queue = h.metal.model.queue }`), taken as a queue handle before the backend's borrow moves into the core; the target's Send/Sync ride the metal crate's cited impls (the tick is one thread-safe queue commit, upstream's ticker thread runs the same). |
| `server/server.zig:82+93+120` | — | `crates/server/src/state.rs` + `crates/cli/src/serve.rs` | The AppState's `keepalive: Mutex<Option<Keepalive>>` (upstream's `srv.keepalive`); both serve paths arm it when `keep_warm_s > 0` and the engine yields a target (the CUDA path included, generically through the trait); the ticker stops after serve returns, before the engine's queue goes away (upstream's Server.deinit order). |

Tests: the lane host's target rides the Engine trait and runs (the new `engine.rs` integration test — a host with a target ticks twice, a bare host keeps None). The metal crate's own keepalive test (the live tick round trip) stood from the earlier tranche.

Gates: Mac lanes 78 + 7 / 0, metal 8 / 0, clippy clean (lib and tests; three pre-existing test-code lints fixed along the way — a dead TestSink, a range-contains, an indexed loop pair).

## Ported (Phase 2, one-hundred-sixty-sixth tranche — the GPU profile's class timings, and the core's file census)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/gpu_profile.zig` | 73 | `crates/metal/src/gpu_profile.rs` (macOS-gated) | **`Class`** (:4 the twelve diagnostic classes, in declaration order), **`Shape`** (:5 the n/k/sk bucket with its calls and GPU seconds), **`Trace`** (:6 — the queue, the enabled switch, the 32 shape buckets with the overflow flag, the per-class calls and seconds; the port splits the counters into an `Arc<Mutex<State>>` the open scopes share, where upstream's Scope writes through its `*Trace`), **`begin`** (:14 an enabled trace opens its own command buffer's compute pass; disabled keeps no buffer — the caller's own encoder keeps its work), **`Scope::cancel`** (:21 the pass ended uncounted), **`Scope::end`** (:27 the pass ended, the buffer committed and waited, a failure reading `ProfileError::GpuFailure`, the seconds counted into the class and the shape bucket — a new bucket while room stands, else the overflow flag), the nullable-trace **`begin`** helper (:67 an inert scope). Tests: the upstream test (disabled profiling counts nothing and holds no buffer) and the missing-trace inertness. |

The core crate's file census closes with this tranche: `engine_api.zig` rides the engine crate (backend/engine/learn/event/request/sampling/logprob), the lane/prompt-cache family rides the lanes crate (cache_modes, lane_host, serial_host, prompt_cache + fake, prompt_imprint, prompt_learn, learned_plan/disk), `safetensors` rides its own crate, `root.zig` is the module tree, the `*_test.zig` files are the tests modules inside their ports, and the Metal-side `keepalive.zig` target already rides crates/metal/src/keepalive.rs. What remains in core is ported: ids_json, npy, keepalive, recurrent_forks, shared_kv (this and the last three tranches) beside the earlier checkpoint/affine/moe/gdn family.

Gates: Mac 8 / 0 on metal, clippy clean on metal.

## Ported (Phase 2, one-hundred-sixty-fifth tranche — the shared KV cache)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/shared_kv.zig` | 270 | `crates/core/src/shared_kv.rs` | **`Shape`** (:6 — `validate`'s gate: lanes 1-16, heads and dims non-zero, a round capacity non-zero, the total slots within u32 and the element count finite; `capacity`, `rowElements`, `activeMask`), **`Round`** (:30 — generation, base, the active mask, each lane's position), **`View`** (:35 — the key count, and for a round's current view its base and generation), **`Cache`** (:38 — the five zeroed buffers allocated once and never grown, the address stability the callers rely on), **`appendPrompt`** (:70 — one prefix until the rounds begin, K already rotated, positions sequential, the aliasing refusal on the caller's slices), **`position`** (:90), **`committed`** (:94), **`begin`** (:98 — the pending gate, the round capacity, the active mask, the generation's ceiling, the per-lane positions, the base's valid bytes cleared), `check` (:115 the round must be the pending one, field equality), **`slot`** (:119), **`put`** (:125 — one write per lane, the row elements' shape, the aliasing refusal, token/position/valid filled, the fill bit set), **`current`** (:139 every active lane wrote), **`commit`** (:146 the active lanes' counts, the rounds', the pending's end), **`abort`** (:155 the base's slots back to holes), **`disjoint`** (:162 the raw-address overlap test over the five buffers), **`visibility`** (:175 — the byte masks [query_row, view.keys] filled from the ready slots; a current view must match the pending round's generation, base and fill, a committed view cannot name keys past the committed count, rows within 1-16 and the output exactly rows×keys). The Zig error set becomes `KvError`. Tests: all three upstream tests — one prompt's two appends with the buffer addresses standing through three rounds, the lane holes' masks (0 at a skipped lane's column, 1 at its own), the earlier rounds' prompt bytes unchanged, the stale-round and sealed-prompt refusals; the incomplete round's no-publish, the double write's refusal, the aborted round's reused base with a new generation and the round capacity's end; and the visibility lease from an aborted round rejected even when the base is reused, plus the cache's own buffers as the output or the k input riding the aliasing refusal (raw-pointer slices, where safe borrows cannot overlap). |

Gates: Mac 78 / 0 on core, clippy clean on core.

## Ported (Phase 2, one-hundred-sixty-fourth tranche — the forked recurrent states)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/recurrent_forks.zig` | 210 | `crates/core/src/recurrent_forks.rs` | **`copyInto`** (:5 — lanes 1-16, a non-empty prompt, stride at least the prompt, the destination exactly lanes×stride, the raw-address overlap refused, zeroed tails), **`Forks`** (:15 — the 64-byte-aligned bytes and snapshots, the sixteen statuses/in-flight bits/step counts; `init` :26 the stride rounded up to 64), `lane` (:36), **`state`** (:40 the size/align gate around the pointer cast — the upstream contract returns a mutable `*T` from the `*Forks`, so the port's `&self → &mut T` carries `#[allow(clippy::mut_from_ref)]` with the discipline cited), `status`/`finish` (:46, finishing twice fine, a canceled lane refuses), `cancel` (:52, a finished lane refuses), `cancelAll` (:57 the active lanes only), **`advance`** (:61 — the status gates, the in-flight bit's reentrancy refusal, the step count's ceiling, the snapshot aside, the callback run, the second status switch: a finished or canceled run rolls back its bytes under the old step count too, and the caller's own error rides `ForkError::Caller`; the in-flight bit clears however the update leaves, upstream's `defer`). The port's statuses/steps/in-flight ride atomics under `advance(&self)` so the callback can hold a shared `&Forks` and cancel or reenter its own lane — exactly what upstream's context closures do; the byte snapshot/restore goes through the raw allocation (cited), sound under the per-lane in-flight exclusion. The Zig error set becomes the `ForkError<E>` enum, defaulting to `Infallible` for the non-advance walks. Tests: all five upstream tests — the 16-lane byte-equality walk against an ordinary recurrence (23 rounds each), the caller-owned blocks' zeroed tails and aliasing/bad-shape refusals (the aliasing reachable only through raw pointers, as upstream slices them), the failed update's restore with the other lanes untouched, the finished/canceled lanes standing while lane 2 advances and cancelAll's gates, and the cancel-during-callback plus reentry rollback with no token counted. |

Gates: Mac 75 / 0 on core, clippy clean on core.

## Ported (Phase 2, one-hundred-sixty-third tranche — the idle keepalive)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/keepalive.zig` | 158 | `crates/core/src/keepalive.rs` | **`now`** (:60 the awake clock's ns) → the port's `now_ns`, the process-start `Instant`'s elapsed — the same monotonic nanoseconds the timing sites read. **`Keepalive`** (:12) — `start` (:26 the thread spawned with the 400 ms default interval, the keep-warm window's ns), `begin` (:37 the busy count up), `end` (:42 the busy count down and the window restarted from the request's end), `due` (:51 no request runs and the window has not passed; 0 or less never due), `stop` (:56 the thread joined), `loop` (:63 sleep, then a due tick). The upstream `Target{ctx, tick fn}` becomes `Arc<dyn Fn() + Send + Sync>`, owned — the struct's own field exists to keep the commit alive for the ticker's life, as upstream's raw pointer does. The interval is read live each loop through a shared atomic (the tests tighten it after start, exactly as upstream writes `k.interval_ns` through the pointer — a first cut that copied the interval into the thread failed the window test and was fixed to the shared read). The Metal target (the tiny command buffer, `metal/keepalive.zig`) lands with the Metal engine's residency tranche — the port's `Engine::keepalive` stub names it. Tests: all three upstream tests — the gated commit's hold/resume around a request, the keep-warm window's close and restart, and the no-thread `due` decisions (inside/past the window, busy, keep-warm 0). |

Gates: Mac 70 / 0 on core, clippy clean on core.

## Ported (Phase 2, one-hundred-sixty-second tranche — the engine's token text and the NumPy headers)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/ids_json.zig` | 21 | `crates/core/src/ids_json.rs` | `write` (:5) — ids as Python's json.dumps writes them, `"[1, 22, 333]"`: the `", "` separator, brackets, nothing else. The text every engine's token SHA is taken over (the CUDA CLI paths' caller, to land with that tranche). Deliberately *not* the server's runtime-object `tokenSha` (tokens.zig:101), which hashes ids joined by a bare `","` — the port's chat.rs `token_sha` already carries that byte-for-byte, and the two texts differ by design. Tests: the upstream test's `[1, 22, 333]`, the empty and single-token lists. |
| `core/npy.zig` | 63 | `crates/core/src/npy.rs` | **`Array`** (:5 descr/shape/rank/data, `count()` the shape's product), **`parse`** (:16 — the `\x93NUMPY` magic, the version-1 16-bit and version-2/3 32-bit header lengths, the header's slice, `'fortran_order': True` refused, the `descr` field, the data's slice past the header, the shape tuple's comma/space-split dims, at most 8), **`field`** (:31 the quoted value after a key), **`shapeText`** (:39 the tuple between the parens after `'shape':`); the error set becomes `NpyError` (NotNpy/FortranOrder/BadHeader), and a header that is not UTF-8 or overruns the bytes reads BadHeader where Zig's raw slices would fault. Tests: the upstream v1-header test (descr `<u2`, count 6, 12 data bytes), a v2 header's 32-bit length, and the two refusals. |

Gates: Mac 67 / 0 on core, clippy clean on core.

## Ported (Phase 2, one-hundred-sixty-first tranche — the server surface's coverage map)

The remaining server files are already carried by the port's earlier tranches; each maps here, so the file list closes:

| Upstream Zig | Lines | Covered by | Notes |
|---|---|---|---|
| `server/prompt.zig` | 134 | `crates/server/src/chat.rs` | `renderIds` (:17) → the port's `render_prompt` at chat.rs:994 (the dangling think opener closed — chat.rs:990's comment cites prompt.zig:27-30); `prepare` (:79) → chat.rs `prepare`; `rewindLen` (:98) → chat.rs `rewind_len` (:1048); `systemPrefixLen` (:117) → chat.rs `system_prefix_len` (:1087); `generationPrompt` → chat.rs `generation_prompt` (:1120); `replySpans` (:57) → chat.rs `reply_spans` (:1139). |
| `server/model_text.zig` | 91 | `tensorfold_core`'s `Tokenizer` + `ChatTemplate` + `RenderOptions` + `render_ids` | ADR-003: the tok/jinja vtable collapses into the crate types. The port's Tokenizer carries encode/encode_special (the `add_special` switch), decode (U+FFFD on partial sequences), token_string, vocab_size, special_token_id (the vtable's `special`), token_bytes; eos_ids ride the server `Text`'s `eos` (hf_text's rule, serve.rs); render/templateSource ride ChatTemplate. |
| `server/hf_text.zig` | 369 | `crates/cli/src/serve.rs` + the core loader | The load walk (tokenizer.json, tokenizer_config.json, config.json, the template override, eos ids by hf_text.zig:126's rule) lives in serve.rs's open path (:271-371, the eos rule cited in place); the tokenizer/template engines are the core crate's. |
| `server/status_routes.zig` | 155 | `crates/server/src/routes.rs` (+ `memory_routes.rs`, `live.rs`, `metrics.rs`) | health (:13, the keyed shape and `reset_peak`), models (:36), metrics (:63), dashboard (:74), stats (:83 + `statsSnapshot` :100) — the port's handlers cite the same lines; the port's health body cites status_routes.zig:26 in place. |
| `server/tool_streaming.zig` | 46 | `crates/server/src/tool_parse.rs` | `deltas` (:886, `stream_tool_call_deltas`: each call's opening delta then its arguments, the `call_{i}` id and `function` type defaults) with its own test (:1117); `wrapCalls` → tool_parse `wrap_calls`. |
| `server/json.zig` | 177 | `crates/server/src/json_parse.rs` + `json_write.rs` | ADR-003: serde_json is the reference implementation the upstream hand-roll mirrors (Python-numbered ints, the dumps spacing the PythonJson writer carries). |
| `server/sse.zig` | 30 | axum's `Sse`/`Event` + `slide.rs`'s Out + the chat/messages bridges | `open`'s 200 text/event-stream is the response itself; `data`/`event`/`done` are Event::data / Event::event(name) / the `[DONE]` data frame — the same wire bytes. |
| `server/log.zig` | 117 | `crates/server/src/log.rs` (159th) | Ported in full except the Conn-bound access lines (the axum middleware tranche). |
| `server/clock.zig` | 10 | `std::time::Instant` at the timing sites | The port's chat.rs/serve.rs timing sites read the same monotonic clock; `seconds()` is the division the runtime objects make in place. |
| `server/hub.zig` | 71 | `crates/cli/src/hub.rs` | isRepoId's character rule, the `~/` expansion, HF_HUB_CACHE → HF_HOME/hub → `~/.cache/huggingface/hub`, the `models--org--name` refs/main resolution — ported with the CLI. |
| `server/cli.zig` | 393 | `crates/cli` (serve.rs, the serve flag table) | The flags map to Config's fields (every field cited at lib.rs's Config); the serve walk is serve.rs's. |
| `server/openai.zig` | 538 | `crates/server/src/chat.rs` | The Gone plumbing, the reply body's shape and the stream bridge — documented with the chat tranches. |
| `server/server.zig` / `listener.zig` / `http_conn.zig` / `http_body.zig` | — | axum + tokio (ADR-004) | The listen/accept/parse/write layer is the axum runtime; the body cap rides the routes (slide's 32 MiB check in place). |

## Ported (Phase 2, one-hundred-fifty-ninth tranche — the server's output lines)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/log.zig` | 117 | `crates/server/src/log.rs` | The `[tensorfold]` output machinery: **`init`** (the silent switch), **`line`** (:25 one `[tensorfold] …` line on stdout — quiet or a test's build-runner channel stays silent; the port's call sites preformat with format! where upstream formats in place), **`raw`** (:34 the live status line cleared first, the line_start switch tracked), **`status`** (:45 the live line redrawn unless a log line is half written — upstream cuts a byte length and would fault on a split UTF-8 sequence, the port walks back to a char boundary), **`clear_status`**, **`refused`** (:69 ``refused <id>: <message>`` cut to 300 characters through reply_text::after_chars — the cut is the head before the tail `after_chars` returns), **`ended`** (:75 ``ended <id> reason=…``, client-left or error). The Conn-bound **`keySuffix`/`request`** access lines land with the axum access-log middleware (the http_conn replacement, ADR-004) — they need the request's peer and line, which the routes layer owns. The port's stdout writer locks `std::io::stdout()` where upstream writes fd 1 under a mutex. Tests: the refused/ended lines (upstream's own test — 301 two-byte characters cut at 300 whole ones, the short pass-through, both ended forms). |

Bug fixed along the way: the server-lib auth tests' two file-key walks both store into the one global `RELOAD_REQUESTED` flag, and Rust's parallel test runner let one test's store be consumed by the other's `match_` (upstream's test runner is single-threaded, so Zig never saw it). The port serializes them behind a test-only mutex (`auth.rs` tests module); five full-suite runs stable.

## Ported (Phase 2, one-hundred-fifty-eighth tranche — the lesson the model writes)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/slide_lesson.zig` | 565 | `crates/server/src/slide_lesson.rs` (macOS-gated) | The prompts of every kind (questions/remember/answer/besides/twins/subject/kinds/same/judge/facts, the steady prompt, the language forms — English's own and the other-language forms that keep the model writing in it, the translate prompt), the constants (`PROBES` 8, `BESIDES` 6, `REMEMBER_PROBES` 4, `CHUNK_CHARS` 6000, `MIN_PROBES` 3, `SWAPPED` 2, `OTHERS` sister/brother/mother/friend), the keep prompts' forty and the personal prompts' eight (`PERSONAL_CHECKS` 3), **`Teacher`** (the keep examples, the turn's end, the other languages' forms, the lesson count — the port's slide route will hold it in a Mutex for the upstream struct's `mutex`/`learning` locks), **`Local`** (another language's keep and personal prompts), **`ask`** (one greedy reply without thinking — the port rides chat::generate_with over the same AppState, upstream's chat.prepare + chat.generate), **`example`** (:520 the head rendered through the template + tokenizer, the answer encoded without special tokens, the turn's end appended, `start` = the head's length), **`turn_end`** (:531 the template's close of an assistant turn, read once from a rendered exchange with the ⁣sliding marker, trimmed of trailing spaces), **`facts`** (:175 short chat's sentences, else the model's fact-finding over 6000-char chunks — upstream steps bytes and would fault on a split UTF-8 sequence, the port walks back to a char boundary), **`lesson`** (:215 the language probe, each fact's part, the keep/personal prompts held or checked by the turning three, the other language's, the near misses aside, steps = min(max_round_steps, round_steps × facts in it)), **`fact_lesson`** (:315 the questions asked, the take walk, the remember round, two held out from the middle and last, the twins, the subject swaps — refs and subjects zipped over the first `SWAPPED`, null subjects skipped — the besides prompts, the addressed and about rewrites; every trained near miss is pushed to the `kept` list the final log names), **`take`** (:288 yes/no about the fact dropped, first-person in the fact's script kept, deduped against the kept refs, the answer asked and cleaned, asks or dropped, the subject of the first two), **`steady`** (:272 three in four trained, every fourth aside — the example is built *inside*, after the aside branch, so a set-aside near miss builds none), **`verify`** (:399 the held questions' recall, the checks' leaks and changes, the steady prompt's loop), **`mine`** (:429), **`recalled_all`** (:443), **`answered_by_any`** (:449), **`subject_of`** (:455 the ASCII-case-insensitive find over the original's bytes — the port's `find_ignore_case`, which a to_lowercase walk would shift for non-ASCII), **`kinds_of`** (:464 the numbered lines, six at most), **`held_back`** (:480 the turning three of the personal prompts), **`same`/`answered`** (:486/:492 the model's yes/no verdicts, a trimmed starts-with-ignore-case), **`keep_examples`** (:500 written once), **`ending`** (:515 the turn's end after a stop, none after a cut — wrapped around the `end` at the personal/local/keep example sites as upstream does), **`owned Example`/`OwnedRequest`** (the plan's own api.Example/api.LearnRequest; the engine's borrowed forms read them at the slide route's submit). Tests: the turning heldBack windows, prompted's wording pick, ending's stop cut, find_ignore_case's ASCII offsets, the prompt constants and the round constants, the Parts/OwnedRequest defaults. |

Gates: Mac 154 / 0 (server lib: the lesson's walk compiles with the server's own completion machinery; five runs stable), clippy clean on server.

## Ported (Phase 2, one-hundred-fifty-seventh tranche — the fact graph)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/slide_graph.zig` | 176 | `crates/server/src/slide_graph.rs` | **`State`** (queued/learning/learned/missed), **`Fact`** (id, text, source, at, state), the **`COMMON`** nineteen words, **`Graph`** — the facts in teaching order, saved to `path` after every change (None: memory only), ids never reused; **`add`** (queued, the id back), **`mark`**, **`clear`** (the file removed; the weights keep what they learned), **`render`** (the document: next, facts with their links joining facts that share a key word of five letters or more off the common list), **`save`** (the renamed temporary, a failed write keeping the old file, under the lock), **`load`** (the shape's refusals, unknown states queued). Upstream's test mirrored (the reopen, the link by Larkspur, the clear without reusing ids). The JSON rides serde_json (the port's json.zig decision); the arena's slices are owned Strings; the lock covers the facts and their writes (upstream's Io.Mutex). |

Gates: Mac 641 / 0 (the graph's persist/link/clear walk mirrored), box 483 / 0. Clippy clean on server.

## Ported (Phase 2, one-hundred-fifty-fourth tranche — the learned prompt states)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/learned_prompts.zig` | 136 | `crates/nemotron/src/learned_prompts.rs` (macOS-gated) | **`path`** (`<dir>/<key>.bin`, the hex key — the upstream test mirrored), **`write_file`/`read_file`** (the NEMT header: magic, position, head flag, the two words of bytes, then the payload — through the core's SHA-256-checked snapshot_file; the position/layout/size refusals), **`probe`** (the 4143-token prompt — a whole chunk, a middle one, a short one — through the backend's prefill with the reuse mark at 4136, the hook saving the state through the registered cache, the bytes hashed with the 0x4e45 seed — upstream's Wyhash digest as the port's SHA-256's first word; the stream and hook ride leaked marks/chunks/prompt and the erased `*mut Metal`/`*mut HookState`, upstream's raw `b: *Metal` in the Hook), **`snap_write`/`snap_read`/`snap_forget`** (the drain before the write, the fresh buffer sized by `snapshot.bytes`, the file removed). The state-file round-trip test (the mismatched position refused). New error variants: `ProbeOutOfStep`, `Prefill`. |
| `core/snapshot_file.zig` | 66 | `crates/core/src/snapshot_file.rs` (landed earlier) | The learned snapshots' SHA-256-checked writes and exact-length reads — upstream's one test mirrored. |
| `families/nemotron/simd_attention.zig` | 126 | `crates/nemotron/src/simd_attention.rs` (landed with the kernels tranche) | The decode attention's source rewriter before M5 (the generated kernels read the simdgroup-matrix layout) and the live layout check — cited in the kernels tranche's row. |
| `families/nemotron/cuda.zig` | 37 | — | The CUDA side's module barrel; the port's `cuda_*` modules are the crate's own barrel (lib.rs). Nothing to port. |

Gates: Mac 641 / 0 (the state-file round-trip and the file-name walks live), box 483 / 0. Clippy clean on nemotron + lanes.

## Ported (Phase 2, one-hundred-fifty-fifth tranche — the lesson's text units)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/slide_units.zig` | 179 | `crates/server/src/slide_units.rs` | **`sentence_end`** (ASCII . ! ? before a space or the end, or 。！？ wherever they stand), **`ends_sentence`**, **`full_stop`** (the half/full-width kin), the **`COMMON`** words, **`notable_word`/`marked_word`** (four letters or more, or a digit; a short capitalised name not first), **`DELIMITERS`**, **`says`**, **`Unit`** (raw/word/first/paired; `notable` — a pair with a non-hiragana character; `marked`), **`Units`** — the iterator (words where a script uses spaces, neighbouring character pairs where it doesn't, one alone staying; punctuation parting them; `normal` — lowercased, no trailing full stop or 's, British "our" as "or"). The port's units own their normalised words (upstream's word borrows the iterator's 48-byte buffer, a word lasting until the next unit — cited). The upstream test mirrored (my/favorite/color/鱈ち/ちり/私, the says pair, the sentence end). |

Gates: Mac 641 / 0 (the units' walk mirrored), box 483 / 0. Clippy clean on server.

## Ported (Phase 2, one-hundred-fifty-second tranche — the layers undone)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/train_back.zig` | 167 | `crates/nemotron/src/train_back.rs` (macOS-gated) | **`Bufs`** — the f32 gradients' 29 buffers sized for `rows` rows (the residual's and normed-input gradients, the adapter's dxa, the shared expert's, the pairs', the Mamba scan's checkpoints/states, the attention's bf16 q/k/v and their gradients, the probs/dscores squares), each `max(size, 16)`; **`Layer`** — the ops bundle, the forward's scratch and prefill layers, the weights, the open block's adapter/gradient/first rank; `raw` (the checkpoint tensors' Ats). **`moe`** (the shared expert's product/restBack/adapterBack/relu2Back/product, the routed pairs in and out through the frozen routes, the route's gradient), **`mamba`** (the out-proj walk, the seven mixer calls, the in-proj product), **`attention`** (the q/k/v qmms, the o-proj walk, the two attention mixers, the q/k/v products with the accumulated dx). The ops' mixer calls go through the Ops; the attention's qmms build a Launch over the ops' raw encoder (upstream's `.{ .k = x.p.k, .e = o.e }`); upstream's `dyn` field is `dyn_` (a Rust keyword). |
| `families/nemotron/train.zig` | 314 | `crates/nemotron/src/train.rs` (macOS-gated) | **`Trainer`** — the sites, the gradients' Bufs, the products' Tmp, the per-layer residual saves and the scratch slots (each part 256-byte aligned), the logits/stats/targets/weights, the transposed LM head, the step's own cache and pool slot; **`init`** (the wide-prefill and shape gate, the head transpose through its own submit, the sites attached); **`step`** (the example's shape and open-block gates, the targets/weights fills, the walk through the backend's submit — loss, grad+Adam, or the sketches/projection), the stats' weighted mean and the recall; `projected`; **`job`** (the embed, per-layer saves/sketches/projections, the head's qmm and softmax, then the backward walk layer by layer with the ops through the raw encoder), **`keep_acts`** (the slot copies both ways), **`sketch_site`** (the answer's first row re-weighed), the part/bytes/slot tables (the prefill_forward.py names through a match on the scratch). New error variants: `UnsupportedShape`, `BadExample`, `NoOpenBlock`. The chunk and ops encoders ride the erased `*mut Enc<'static>` pointer (upstream's `e: *Enc`). |
| `launch/ops forms` | | `crates/nemotron/src/prefill_launch.rs`, `train_ops.rs` | **`Launch`** — the encoder rides the erased pointer (`e: *mut Enc<'static>`), its methods reborrows per call, `enc()` the accessor; the Ops the same (`enc()`), the mixers through it. The removed `'e`/`'g` lifetime args: the erased pointer is upstream's `e: *Enc` exactly. |

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/train_back.zig` | 167 | `crates/nemotron/src/train_back.rs` (macOS-gated) | **`Bufs`** — the f32 gradients' 29 buffers, sized for `rows` rows (the residual's gradient, the normed-input gradient, the adapter's dxa, the shared expert's, the pairs', the Mamba scan's checkpoints and states, the attention's q/k/v bf16 and their gradients, the probs/dscores squares), each `max(size, 16)`; **`Layer`** — the ops bundle, the forward's scratch and prefill layers, the weights, the open block's adapter/gradient buffer/first rank; `raw` (the checkpoint tensors' Ats). **`moe`** (the shared expert's product/restBack/adapterBack/relu2Back/product, then the routed pairs in and out through the frozen routes, the route's gradient through the normalized sigmoid scores), **`mamba`** (the out-proj walk, then the seven mixer calls — tf_train_dt, ssm_fwd, gate_back, ssm_back, ssm_bc, conv_back, dt_back — and the in-proj product), **`attention`** (the q/k/v qmms, the o-proj walk, the two attention mixers, the q/k/v products with the accumulated dx). The ops' mixer calls go through the Ops (train_ops.zig's mixer/mixer2); the attention's qmms build a Launch over the ops' raw encoder (upstream's `.{ .k = x.p.k, .e = o.e }`); upstream's `dyn` field is `dyn_` (a Rust keyword). |

Gates: Mac 639 / 0 (the trainer.s walk compiles; the layers. walks gated with it), box 483 / 0. Clippy clean on nemotron + lanes.

## Ported (Phase 2, one-hundred-fifty-first tranche — the lone stream's GPU rounds)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/gpu_round.zig` | 548 | `crates/nemotron/src/gpu_round.rs` (macOS-gated) | **`Round`** — the round's buffers (the 24-block args at the nemotron_round.metal A_* offsets, the two windows, the draws, the 64-round records ring, the head's h0, the four level templates and their live counts, the context, the second choice, the attention templates), the cache through the upstream pointer, the two state slots and the parity. Its **`chain`** (the absorbed root's tf_round_root or the gather, the head's knobs pinned for the walk, the bars from the costs, the levels' gated stepAts — level 1 records the later levels' counts into the round's tmpl slot, level 0 reads live0 — and tf_round_top1 per level: the draft, its chance and the stop in one kernel), **`round`** (tf_round_args lays the verify's whole argument sheet, attsel for the trees, the shared forward through the RoundArgs' offsets with the GpuTree's dual gates, tf_round_accept records the ring slot, then the draft unless split), **`draft`** (tf_kv_compact per attention layer, the gather, absorbAt with the args' rows, tf_round_copy, the chain, the tail, the sib pricing), **`hand_over`** (the cache and stream as a lane-core round leaves them), **`bars`** (the top-1 products' clears from the costs), **`run`** (the opening pass, the seeded state and context, the first window's chain, the loop — `ahead` submissions against the flight count, the records' reads: by_rows/head_kept/copied/siblings/guesses, the copy pricing through the lanes' copy lanes, the commits, the hand-over on the hook's ask, the sib_scale's update). The `windows`/`by_cap`/`paused` counters ride the result. The round loop's clock halves (the wall-clock gaps) land with the serve round; `profile`/`level_bench` defer with the Profiler. |

Gates: Mac 639 / 0, box 483 / 0. Clippy clean on nemotron + lanes.

## Ported (Phase 2, one-hundred-fiftieth tranche — the Metal backend, its timings and the prompt states)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/backend.zig` | 559 | `crates/nemotron/src/backend.rs` (macOS-gated) | **`Metal<'m>`** — the model through the port's borrow (upstream's `*Model`), the options (`chunk` 2048, `drafts`, `streams` 8, `batch_rows` 32, the block's Arc), the pool and scratch its own, the head (its pool through the upstream pointer, its block a shared Arc), the prompt chunks' prefill, the per-stream caches keyed by the stream pointer (the qwen35 discipline), the token ring (`next`/`landed`, `take`/`slot`, the host-fed slots), the flights of retained command buffers over the core Fence, the timings and costs, the geometry/members/ranks/concurrent knobs. **`submit`** takes the body as a closure over a reborrow of the backend (upstream's `body: anytype` with its `encode`), the fence wait/update around it, the retained buffer pushed; **`land`** waits, records the GPU ms by kind; `drain`/`wait`/`slot`/`take`/`feed_slot`/`settle`/`draw_of`/`slot_for` (upstream's cache-taking form)/`hold`/`compact_now`. The vtable: **`prefill`** (the chunk pipeline with the wide prefill past fused_rows 16, the head absorbs in window-sized calls, the snapshot reuse restore, the reuse hooks), **`first`/`queue`** (the draws behind ring slots), **`read`** (the ring wait), **`verify`** (the shared windows' ids staged to fresh slots, the compactions, the one-stream body or the copy_ids fan-in, the draws at each row's position), **`keep`** (the prefix or the recorded path's compaction), **`draft`** (the batch's absorbs, the tree gathers through head_tree, the chains with the ranks knob), **`alternatives`**, **`release`**. The `#![allow(clippy::not_unsafe_ptr_arg_deref)]` rides the lib (the lanes Backend's documented stream-pointer invariants; the qwen35 backend's allowance). |
| `families/nemotron/timing.zig` | 227 | `crates/nemotron/src/timing.rs` (macOS-gated) | **`Kind`** (prefill/step/verify/draft), **`Timing`** (ms/counts/encode_ms/dispatches, gpu/encode per kind), **`Costs`** (the window table 1-16 + the wide 20-33, the shared rounds' widths, the head step; the port's `Cost` width u32 — the cache's key includes the executable's bytes, so the layout stays per-build), **`measure`** (the cache hit, the clock warm-up, the cost_rule walk with the head sampled between widths, the reference-drift retime, the shared widths' fastest runs, the save both ways) over the port's cost pair with the timers as raw-pointer structs (upstream's two structs point at the same `*Metal`; the rule's walks are strictly sequential), `median`/`width_of`/`Reference`, **`RoundClock`** (the GPU ms plus the recent rounds' median host gap). `profile` defers with the port's Profiler (the phases'-spans seam; the per-kernel probe lands with the cost harness). |
| `families/nemotron/snapshot.zig` | 144 | `crates/nemotron/src/snapshot.rs` (macOS-gated) | **`Snap`** (a kept state's `at` tokens in one buffer), **`bytes`** (the fixed Mamba conv+SSM states, then a key and value row per KV head and attention layer a token — the upstream test mirrored), **`Copies`** (the parts alongside each other, tf_copy_u32, into or out of the snap, the byte count asserted), **`save`/`restore`** (the stream's step checked, the fresh slot taken and given back on a failed submit, `cache.advance` after), **`drop_snap`** (the drain before the buffer frees), **`Cached`** (the prompt cache's functions over the backend; the `*anyopaque` erasure belongs to the serve glue). New error variants: `BatchTooWide`, `PositionsNotAChain`/`SharedTreesNotBuilt`/`SampledTreesNotBuilt`, `NothingToKeep`, `NoDraftHead`, `SnapshotSize`/`SnapshotOutOfStep`/`SnapshotLayout`, `Lanes`, `LanesFence`, `BackendRestores`. |

Gates: Mac 639 / 0 (the snapshot's bytes walk live; the backend and the timings stand ready for the serve round's walk), box 483 / 0. Clippy clean on nemotron + lanes.

## Ported (Phase 2, one-hundred-forty-ninth tranche — the timed costs' cache and rule)

| Upstream  `families/nemotron/train.zig` | 314 | `crates/nemotron/src/train.rs` (macOS-gated) | **`Trainer`** — the sites, the gradients' Bufs, the products' Tmp, the per-layer residual saves and the scratch slots (each part 256-byte aligned), the logits/stats/targets/weights, the transposed LM head, the step's own cache and pool slot; **`init`** (the wide-prefill and shape gate, the head transpose through its own submit, the sites attached); **`step`** (the example's shape and open-block gates, the targets/weights fills, the walk through the backend's submit — loss, grad+Adam, or the sketches/projection), the stats' weighted mean and the recall; `projected`; **`job`** (the embed, per-layer saves/sketches/projections, the head's qmm and softmax, then the backward walk layer by layer with the ops through the raw encoder), **`keep_acts`** (the slot copies both ways), **`sketch_site`** (the answer's first row re-weighed), the part/bytes/slot tables (the prefill_forward.py names through a match on the scratch). New error variants: `UnsupportedShape`, `BadExample`, `NoOpenBlock`. The chunk and ops encoders ride the erased `*mut Enc<'static>` pointer (upstream's `e: *Enc`). |
| `families/nemotron/train.zig` | 314 | `crates/nemotron/src/train.rs` (macOS-gated) | **`Trainer`** — the sites, the gradients' Bufs, the products' Tmp, the per-layer residual saves and the scratch slots (each part 256-byte aligned), the logits/stats/targets/weights, the transposed LM head, the step's own cache and pool slot; **`init`** (the wide-prefill and shape gate, the head transpose through its own submit, the sites attached); **`step`** (the example's shape and open-block gates, the targets/weights fills, the walk through the backend's submit — loss, grad+Adam, or the sketches/projection), the stats' weighted mean and the recall; `projected`; **`job`** (the embed, per-layer saves/sketches/projections, the head's qmm and softmax, then the backward walk layer by layer with the ops through the raw encoder), **`keep_acts`** (the slot copies both ways), **`sketch_site`** (the answer's first row re-weighed), the part/bytes/slot tables (the prefill_forward.py names through a match on the scratch). New error variants: `UnsupportedShape`, `BadExample`, `NoOpenBlock`. The chunk and ops encoders ride the erased `*mut Enc<'static>` pointer (upstream's `e: *Enc`). |
| `launch/ops forms` | | `crates/nemotron/src/prefill_launch.rs`, `train_ops.rs` | **`Launch`** — the encoder rides the erased pointer (`e: *mut Enc<'static>`), its methods reborrows per call, `enc()` the accessor; the Ops the same (`enc()`), the mixers through it. The removed `'e`/`'g` lifetime args: the erased pointer is upstream's `e: *Enc` exactly. |

## Ported (Phase 2, one-hundred-forty-eighth tranche — the prefill chunks and their mixers)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/prefill.zig` | 328 | `crates/nemotron/src/prefill.rs` (macOS-gated) | `LANE_ROWS` 128, `SSD_STEP` 256, **`Raw`** (a 4-bit linear's weight/scales/biases Ats), the per-kind **`Mamba`/`Moe`/`Attention`/`Layer`** (the checkpoint's own layout), **`Scratch`** (the chunk's 48 activations, each `max(size, 64)`), **`Chunk`** (the encoder, the forward, the stream's cache, the pool slot; `launch` — a fresh Launch per batch with the encoder reborrowed; `carries`; **`linear`** (lane_qmm to 128 rows, else MLX's qmm); `rms`/`add`/`relu2`), **`Prefill`** (the per-layer raws and kind indexes from the checkpoint, the Mamba layers' A from their A_log through mamba_a's own command buffer, the ones' gated norm; **`chunk`** (context → embed → the layers → final), `embed` (tf_embed_b4_g64), `layer` (the input rms, the mixer by kind, the residual add), `final`), `tensorAt`/`tensor`/`rawLinear`. The port's Prefill borrows the model's kernels and weights (`Prefill<'m>`); `GpuFailed` joins the error set. The launch keys' live gate (the 7 tf_* kernels and the 23 custom_kernel_tf_ glue entry points). |
| `families/nemotron/prefill_mixers.zig` | 200 | `crates/nemotron/src/prefill_mixers.rs` (macOS-gated) | **`mamba`** (the in-proj through Chunk::linear, conv_pack/conv/conv_act/conv_keep — the conv state read at the cache's slot, written at the fresh one — mamba_dt, the SSD steps of 256 with the flip-flop states and the carry chain (segsum, scan, decay, the two gemms, b_heads, dtx_decay, the state carry through exp/cf/gemv when rows came before), y_out, skip, gate, the gated norm over `ones`, scale_cols by the layer's norm, the out-proj with slide + adapter), **`attention`** (to 128 rows: the qkv coop and tf_kv_write at the cache's length; wider: the three qmms and kv_put; the causal NAX attention at the 12 strides and D^-0.5, the o-proj with slide + adapter), **`moe`** (the gate's matmulNt, tf_route_topk, the counting sort, the rows_take/gather_qmm pairs past 16 pairs and 4 rows an expert else the gather_qmv path, sort_inverse, tf_moe_combine_rows, the shared expert's up/relu2/down with slide + adapter, the add). Each batch's scratch Ats hoist before its launch (the Chunk's whole borrow); the upstream had no tests — the launches ride the keys' gate. |
| `error.zig` | | `crates/nemotron/src/error.rs` | `GpuFailed` joins the enum (upstream mambaA's error). |

Gates: Mac 631 / 0 (the prefill keys' live gate), box 483 / 0. Clippy clean on nemotron + lanes.

## Ported (Phase 2, one-hundred-forty-seventh tranche — the prefill launches, the training ops and the lessons' sites)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/prefill_launch.zig` | 151 | `crates/nemotron/src/prefill_launch.rs` (macOS-gated) | **`At`** (a buffer and a byte offset; `of`/`plus`), **`Launch`** (`go` — inputs, the int32 P array `n` entries zero-padded through the port's new `Enc::set_bytes` (upstream's `e.e.setBytes`), optional extra bytes, outputs, dispatch; `glue` (the `custom_kernel_tf_` entry points); `gemm` (steel_gemm_fused_nax, the variant name's six tags), `matmulNt` (MLX's M5 routing: the NAX gemm or split-K + its fp32 sum), `attention` (causal NAX, the 24-int P array), `scan`, `conv`, `qmm` (the 4-bit product or split-K), `gatherQmm`, `gemv`), and **`splitkParts`** (MLX's partition rule). Upstream's split-K test mirrored. The port's `Launch` splits the encoder's borrow from Enc's own lifetime (`<'a, 'e, 'g>`). |
| `families/nemotron/train_ops.zig` | 250 | `crates/nemotron/src/train_ops.rs` (macOS-gated) | **`Shape`/`Heads`** (the mixer kernels' C structs), **`Tmp`** (the products' scratch), **`SLICES`** 8, **`mm`** (the training NAX gemm), and **`Ops`** — the kernels and prefill kernels by reference, the encoder, the tmp: `product` (narrow → dequant_t → the splitk gemm → add), `experts` (an expert's rows streamed by slice, part + sum), `rmsBack`, **`adapterBack`** (project through layers::project, then lora_db, lora_dxa, lora_dx), `project`, `sketch`, `relu2Back`, `pairsIn`/`pairsOut`, `routeBack`, `restBack`, **`adam`**, `zero`, `widen`, `mixer2`/`mixer` (upstream's anytype constants as the port's Copy generics). Upstream had no tests; the port's gate: every kernel key the ops can look up resolves against a full live load. |
| `families/nemotron/adapters.zig` | 233 | `crates/nemotron/src/adapters.rs` (macOS-gated) | The lessons' constants (`BLOCK` 16, `MAX_RANK` 512, `SCALE` 10, `AVOID_DIMS` 192, `CANDIDATES` 64, `HYPER`, `A_NORM`, `UNIT`, `SHUT`), **`Site`** (a/b/tau/gb/mb/vb/kept/avoid/seek; `adapter` as the forward's `Adapter`; `gate` as a raw pointer into the tau buffer's shared storage, upstream's returned pointer), **`Sites`** (`init` — nine zeroed buffers a layer plus the three shared; `attach` (every layer's adapter on/off); `first`; **`frame`** (the port partitions the sites in contiguous runs where upstream strides them — each site's walk is its own, the result the same; the sketches made orthonormal with the avoid set removed); **`open`** (a shut block's directions from `choice`, the gate at SHUT; `LearnedChangeFull` past the ranks — a new Error variant), **`plain`** (a lowered gate rebuilt, opened to −inf), **`close`**, **`adam`** (the corrections at the step count), **`keep`/`restore`** (the open block's b and moments), **`clear`**). The port's live gate: a block opens shut at every layer, frames to unit sketches, rebuilds plain, closes, and the cap refuses. |
| `families/nemotron/model.zig` | 112 | `crates/nemotron/src/model.rs` (macOS-gated) | **`Model`** — the gpu (`Arc<Gpu>`, the qwen35 model.rs shape) beside a fresh `Queue`, the config (read + checkShapes + the dt-limits refusal), the Metal-resident checkpoint, the weights, the run-time kernel set and the prefill kernels — the two compiles overlap the weights load in a scope (upstream's two spawned Compile.runs), the frag layout check, and the simdgroup-attention check on chips without tensor units; `load_weights` (the shards, then mtp-4bit.safetensors under the `mtp.` namespace when present, the draft ids when the checkpoint drafts, learned::split → weights::load → learned::attach). The error set grows `NoMetalDevice`/`UnsupportedTimeStepLimit`/`WeightsLoad`/`ShardFiles`/`Frags`/`SimdAttention` and the config mapping. Upstream had no tests; the model's surface is exercised by the backend and GPU-round tranches. |
| `families/nemotron/nemotron.zig`, `cuda.zig` | 31, 37 | — | The family's module barrels; the port's lib.rs is the barrel (the CUDA side is its own cuda_* modules). Nothing to port. |
| `families/nemotron/head_tree.zig` | 141 | `crates/nemotron/src/head_tree.rs` (macOS-gated) | The MTP head drafting a tree of lanes: **`Plan`** (each lane's step by depth — the lanes with children, their order j, the first j and count a depth, the deepest; `from` — the top-k slot a lane's ranks come from, its parent's step), **`draft`** (the root step through stepAt with its out in the scratch's ids, the root's row copied to hids; per depth: tf_lane_tokens writes the window's tokens and the stepped lanes' pass ids from the cache's top-k, tree::gather brings each stepped lane's parent step's output row into pass_h, the ancestor tables written through the head's scratch (the pass's host-side write), prep → the tree attention (Kvs tree/deepest/write/tables) → norm2 → moe → the rows copied to hids → the draft coop → topRows at 1 + j0; the cache's mtp_len keeps the root's row, the trunk the rank-0 path's steps through chain_lanes). Upstream's Plan test mirrored. |
| `families/nemotron/choice.zig` | 207 | `crates/nemotron/src/choice.rs` | **`Choice`** — the steady and fact rows' second moments a layer, the kept rows, each example's first answer row's place; `add` (a row weighs as all after it at `first`), **`choose`** (the layers' walks in runs — the port partitions the layers in contiguous runs where upstream strides them, each layer's outputs taken out for the walk), the layer walk (`outweigh`'s directions + Fisher's discriminant as the gate direction, orthonormal, the gate above every steady row's cosine + margin, the hits and opens, a gate nothing clears shuts), **`refit`** (K = O (F + lambda S + mu)^-1 through subspace::solve, the coef multiplied through), `weight` (a first answer row weighs 8). Upstream had no tests; the port's gates: the row weights, and a fact set along one direction opens at every layer, refits, and a reset clears. |
| `error.zig` | | `crates/nemotron/src/error.rs` | `LearnedChangeFull` joins the enum (upstream adapters.zig:140); `CkTensor`/`ShardEdit` carry the checkpoint and shard-write failures through (upstream's error propagation through learned.zig). |
| `families/nemotron/learned.zig` | 188 | `crates/nemotron/src/learned.rs` (macOS-gated) | **`Residuals`** (each layer's optional bf16 residual — the port's array drops on error as upstream's free does), **`moduleName`/`inWidth`** (the kind walk), **`split`/`splitOne`** (a bf16 projection quantized in place: the codes owned by the checkpoint, the words/scales/biases through the port's code_regions split of one buffer, the residual = value − dequant, the checkpoint's three tensors replaced), **`attach`/`residual`** (the weights own the residuals; the layers' slide slots), and the **`Fold`/`write`** bake (the first `ranks` folded over every touched layer's projection — dequant + residual + the scale·b axpys — bf16 out, the shard written through shard_edit::bake; the port hands each thread a contiguous run of folds where upstream hands out indexes, each fold its own). Upstream had no tests; the port's gate: the kind walk names each module and width. |
| `core/shard_edit.zig` | 311 | `crates/core/src/shard_edit.rs` | **`Replacement`** (a tensor written over `name`, its `drop` companions), **`linked`** (the folder's shard/index/config that are symlinks or hard-linked — the write's refusal), **`bake`** (the edits validated — a weight, its bytes its shape — grouped by shard through the index's weight_map, each shard in place (same dtype and span, no companion present, the pwrites fsynced) or rewritten (tensors in their old order at contiguous offsets, the header rebuilt with `__metadata__` first and the pad to 8, through path.tmp + rename), then the index (drops removed, `total_size` grown) and config.json (each module marked unquantized) — the JSON walks keep the files' key order (serde_json's preserve_order; the shards parse through the safetensors reference crate, the headers by raw span). Upstream's two tests mirrored: the affine weight's rewrite (b's bytes the original tail, its start 32, total_size 44) and the linked walk. |

Gates: Mac 624 / 0 (the sites' walk and the ops' keys live), box 483 / 0. Clippy clean on nemotron + lanes.

## Ported (Phase 2, one-hundred-forty-eighth tranche — the prefill chunks and their mixers)

## Ported (Phase 2, one-hundred-forty-sixth tranche — the MTP draft head and the GPU round's foundations)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/mtp.zig` | 223 | `crates/nemotron/src/mtp.rs` (macOS-gated) | **`Head`** — the Mtp weights by reference, its own Scratch, the cat/cat_xs/hid buffers and the tree walks' hids/pass_h/pass_ids (head_tree.zig:60-107, a later tranche), the defaulted knobs (`topk`, `gpu`, `keep_hid`, `fused` — on when the core has no row kernels, `geometry` 1, `absorbed`, `pick`, `block`). Its methods: `forward` (the pass over this scratch at the head's geometry), **`prep`** (the fused tf_head_prep → coopParts → tf_head_norm chain when eh splits, else embed → the two norms → xsum_5376 → coop eh → norm → xsum_2688), **`absorb`** (prep + qkv + kvWrite, the cache's mtp_len grows), **`absorbAt`** (the write-from row read on the GPU), **`step`/`stepAt`** (attend or attention by the absorbed flag, norm2, moe, the hid copy, coop draft, pick, the level's top-k alongside), **`topRows`** (tf_topk_probs into the cache's level slot), **`chain`** (absorb at depth 0, the block pass for greedy chains past one level, else stepAt per level with the draws keyed at the chain's first position + j; the cache's levels/trunk/kept row restored), **`blockPass`** (the block's placeholder rows copied after row 0's h, one multi-row pass, greedy picks, the placeholder rows' kv dropped). Upstream had no tests; the port's gates: the draw positions chain (at), and every kernel key the head can look up resolves against a full live load. |
| `families/nemotron/head_block.zig` | 37 | `crates/nemotron/src/head_block.rs` (macOS-gated) | **`Weights`** — bf16 [lanes, D] rows: `random` (the port's xorshift64* + Box-Muller fill — upstream seeds Zig's DefaultPrng, the exact stream is not a fixture), **`load`** ("TFBLOCK1", u32 lanes, u32 D, bf16 rows; the port's read is uncapped, the length check rejects the bad sizes either way). The loader's parse and rejects tested live. |
| `families/nemotron/round_depth.zig` | 35 | `crates/nemotron/src/round_depth.rs` | **`Depth`** — the GPU rounds' head depth: the last 8 rounds' keeps, `next`'s two switches (deep windows whose keeps clear nothing past 4's row drop to 4; shallow windows that kept 5+ every round climb back to the most; upstream's `switch_`), fixed depths stay. Both switches tested. |
| `families/nemotron/gpu_round_api.zig` | 54 | `crates/nemotron/src/gpu_round_api.rs` | **`Options`/`Result`/`Hooks`** — the round's options (depth, ahead, the stop's power and bar, trees/siblings, the copy lanes' pricing knobs, the two benches), its counts (by_rows/by_cap/head_kept, siblings/guesses), and the host hooks in the cuda_lone.rs boxed-callback shape (`yield_now`). |
| `families/nemotron/copy_lanes.zig` | 127 | `crates/nemotron/src/copy_lanes.rs` | **`Costs`** (ms by window rows: proportional below the first width and past the last, interpolated between), **`Hits`** (decayed offered/landed by a copy row's place, the pooled share, a row's share with its prior), **`Copy`** (`observe` by copy/tail rows, `headShare`, `rows` (the expected-tokens rate over the window table, the sixteenth-round short copy), `tails`); `MAX_ROWS` 30. Upstream's pricing test mirrored exactly. |
| `families/nemotron/subspace.zig` | 206 | `crates/nemotron/src/subspace.rs` | The lessons' small dense linear algebra: **`dot`** (the 8-lane accumulation kept, the ordered reduce), **`axpy`**, **`orthonormal`** (twice against the earlier rows, a vanished row zeroed — the negated comparison's NaN branch cited), **`remove`**, **`outweigh`** (the generalized eigendirections: the ridge, the two L^-1 passes, Jacobi, the descending order, L^-T and orthonormal out), **`solve`**, and the private cholesky/lower/upper/jacobi (upstream's `std.math.sign`-at-zero spelled out). Upstream's orthonormal/outweigh test mirrored. |
| `state.zig` (helpers' reach) | | `crates/nemotron/src/state.rs` | `options`/`iota` join the crate's surface (pub(crate)) — the head's buffers and the trunk reset. |

Gates: Mac 621 / 0 (golden 2/2 byte-identical, e2e 1/1), box 483 / 0. Clippy clean on nemotron + lanes.

## Ported (Phase 2, one-hundred-forty-fifth tranche — the Nemotron forward, its layers and the tree)

One multi-file tranche: forward.zig, layers.zig and tree.zig pass `Forward` through each other, nothing in the cluster compiles alone (the kimik3 T128+129 precedent).

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/forward.zig` | 360 | `crates/nemotron/src/forward.rs` (macOS-gated) | **`Head`/`Sampled`/`Draw`/`Store`/`Seg`** (a segment's rows, its cache by reference, its store, draw, and the two GPU-side round forms), **`ints8`** (the kernels' 8-i32 padding), and **`Forward`** — owned Config, the kernels/weights by reference, the scratch through the upstream pointer (`s: *mut Scratch`; the pass's host-side writes cite their sites), the pool by reference, geometry/members/round. Its methods: `mp`/`mdims`, **`coop`** (the row-projection fast path, then the coop variant by block/edge, the split-K form only for the narrow in/out/eh projections and only while the partials fit the scratch), **`rowCall`**, `coopSplit`/`coopParts`, `splitsAt`, `xsum`, **`body`** (embed → rms → xsum, the tree tables' host walk, the per-layer kind walk with the attention Kvs per segment), **`draw`** (`.last` per segment, `.all` in one head pass), `pick`/`pickAt` (argmax with the map flag, or the sampler), **`sample`** (seeds/positions/cfgs/caps padded to 8, tf_sample_full past the 1,024 candidates — `fullVocabulary` from the lanes), `embed`, `rms`, `norm`, `copyIds`; `splitK` stays beside the scratch's part_cols (state.rs, re-exported); `splits`/`splitOn` (TF_COOP_SPLIT, the port's AtomicU8). Upstream's split_k test mirrored, plus the port's live gate: every kernel key the pass can look up — the coop variants per key, the split forms for in/out/eh, the group norms, the experts' geometries and member forms, the attention partials — resolves against a full live load (upstream's comptime index was the compile-time gate). |
| `families/nemotron/layers.zig` | 482 | `crates/nemotron/src/layers.rs` (macOS-gated) | **`Tables`** (each virtual row's segment, place, store slot, parent and three ancestors + the replayed input row; `of` walks the segments' replayed + new rows and assigns the branch parents' tree-state slots; the port zero-fills the arrays upstream leaves undefined; `bytes` = the first max(n, 8) entries — the ≥8 rule), `parentOf`, **`RoundArgs`** (a GPU round's tables and routed rows at byte offsets), **`mamba`** (tf_tree_conv with va/vb/segi on the host or the round's offsets, tf_tree_scan with vc too and the (0, inf) dt clamp, the gated group norm whose MP is a kernel variant, out_proj, slide + adapter), **`moe`** (the router, the shared up + relu2 alongside, route vs route_group by rows with the round's rows offset, the probe's copyIds + counter, the shared down, the routed experts in two passes — expert_rows/expert_geo by members and geometry, the one-row UIDS form, add_norm_moe_xs), `rest`/`adapt`/`project` (the learned change: lora_in, the gate, lora_out), **`Kvs`/`GpuArgs`**, **`attention`/`attend`** (qkv, the per-segment kv writes, then per segment: the tree rows through tree.rs or the partial+merge chain with the lone-row fast path, xsum_4096 and o_proj with slide + adapter), `chainAttend`, `kvWriteAt`/`kvWrite`, `partial`. |
| `families/nemotron/tree.zig` | 189 | `crates/nemotron/src/tree.rs` (macOS-gated) | **`tables`** (each row's depth and its ancestors' rows by depth into the scratch's shared buffers — the pass's one host-side write, through the upstream pointer), **`attention`** (the whole-tile shared pass, the path tail from `first`'s table rows, the merge), **`GpuTree`/`Dual`** (the two paths' gates: the chain path at entries 8a, 8a+1, the tree path from 8a+2 — the port's raw view of the recording, the run_tiles disjoint-region seam), **`attentionGpu`** (the dims read from the round's args buffer), **`compact`** (a kept path's kv rows to the cache's next rows, tables padded to 8), **`gather`** (the kept rows in path order for the head). Upstream's pure depths/ancestors test mirrored, plus the port's live gate: the real scratch walk over the Lightning config. |
| `core/lanes/gpu_full.zig` (predicate half) | 27 | `crates/lanes/src/gpu_full.rs` | **`full_vocabulary`** (top_k off, or past the 1,024 candidates tf_gpu_sample keeps; `CANDIDATES` from upstream gpu_rule.zig:7) — the sampler predicate the forward's `sample` asks; the host reference's plan/race/mass lands with the lanes' sampling-reference tranche. |
| `state.zig` (Scratch probe fields) | | `crates/nemotron/src/state.rs` | `route_log`/`route_at` join the scratch (upstream state.zig:226-227 — the MoE probe's picks buffer and its layer counter; the port's Cell, the pass increments it through a shared scratch); `Kv` derives Clone (a handle copy, upstream's value copy). |
| `encoder.zig` (the gate swap) | | `crates/nemotron/src/encoder.rs` | **`set_gate`** — upstream re-points `e.gate` between a window's chain and tree paths mid-pass; the port erases the active gate to raw parts (`GateRaw`), so `Enc` loses its second lifetime and the gate's recording stays the caller's for the dispatches (qwen27's `*mut Runner` seam). `Gate`'s form and `with_gate` unchanged. |

Gates: Mac 613 / 0 (the kernel-key and tree-tables walks live), box 483 / 0. Clippy clean on nemotron + lanes.

## Ported (Phase 2, one-hundred-forty-fourth tranche — the Nemotron pipelines)

The run-time compile set whole: the 158-slot index, the source hash, the tensor-inline probe and the prebuilt fallback, the ten-worker compile.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/kernels.zig` | 303 | `crates/nemotron/src/kernels.rs` (macOS-gated) | **The name tables** (the glue's nine, the tree's eight, the round's nine, the head's two, the sample pair, the train twenty-five and the mixers' nine, the rows six — and the twelve geo names upstream prints at comptime over the six geometries, the port's literal cross-checked against the print in a test), **`keyOf`/`index`** (the segment walk in manifest order — generated, glue, geo, rows, tree, round, head, sample, train, mixers — 158 slots; upstream's comptime `@compileError` on an unknown key is the port's panic), **`sourceHash`** (Wyhash 0x6e over the 76 generated sources, the six fixed decode files, nax.h, the core row projection, the packed metallib and the twelve prefill texts — a learned prompt state's identity; upstream's list hashes no train source, kept byte for byte), **`tensorInlineOk`** (the uint4b_format probe compiled under MLX's options) and **`load`** (the probe refusing → the prebuilt metallib or `PrebuiltMetallibMissing`; the 76 generated jobs plus ten fixed — glue, the two geo instantiations of the generated expert sources with their template lines, the rows pair, the tree with `#define TF_SIMD_LAYOUT 1` before the M5, round, head, sample, train, mixers; the attn_partial sources rewritten through simd_attention before the M5; ten workers and the calling thread; the flat pipelines in slot order; the core's row projections on chips without tensor units). Upstream's four tests mirrored (the sampler's 1,024 threads a row, the packed selection's ≥30 coop/up_relu2 keys, the probe-or-metallib rule, the metallib carrying every packed function) plus the port's live gate (the full 158-pipeline load, the hash deterministic across loads). |
| `metal/library.zig` | | `crates/metal/src/library.rs` | `unsafe impl Sync for Library` — the prebuilt metallib is one library handed to every packed job (upstream's `job.prebuilt`), and the compile workers share it; an MTLLibrary is immutable once compiled. |

## Ported (Phase 2, one-hundred-forty-third tranche — the Nemotron encoder)

The forward's dispatch wrapper, with two live-caught selector bugs fixed.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/encoder.zig` | 113 | `crates/nemotron/src/encoder.rs` (macOS-gated) + `crates/nemotron/tests/encoder.rs` | **`Enc`** (the mx.fast.metal_kernel-shaped wrapper: whole-thread dispatch with the group clamped to the grid, the concurrent-encoder barrier before every dispatch not marked `alongside`, the bytes/buf/pipe walks) and **`Gate`** (a level's dispatches as whole threadgroups, their counts read from `live` — zeros skipped — or recorded into `tmpl` for the GPU to copy to later levels). The profiler rides the phases' spans (upstream's per-kernel probe lands with the cost harness). **Two live-caught selector bugs**: (1) the indirect dispatch's selector is upstream's `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:` — the port's first pass invented a 4-part selector that doesn't exist (the doesNotRecognizeSelector threw under lldb's objc_exception_throw breakpoint); (2) the msg_send's receiver rides the encoder ref's own object pointer (`ForeignTypeRef::as_ptr`) — an earlier cast through the reference doubled the indirection and sent the walk to the wrong object. The probe pipeline carries `indirect: true` (upstream's kernels all set it; the indirect dispatch refuses without it). **Both tests live**: `the_encoder_runs_whole_threadgroups` (the halving walk's whole-threadgroup dispatch, the alongside skip, 100 ones landing) and `the_gate_runs_indirect` (the template's [2,1,1] recording, the indirect dispatch's 64 threads, the writes landed). |
| `metal/encoder.rs` (dispatch_indirect) | | `crates/metal/src/encoder.rs` | The encoder's indirect dispatch (upstream command.zig:160  dispatchIndirect) — the selector + the foreign-ref object read. |

Gates: Mac 603 / 0 (the encoder walks live), box 483 / 0. Clippy clean on nemotron + metal.

## Ported (Phase 2, one-hundred-forty-second tranche — the Nemotron state)

The streams' caches: the slot pool, the per-stream KV, and the forward scratch.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/state.zig` | 298 | `crates/nemotron/src/state.rs` (macOS-gated) | **`Pool`** (Mamba states by slot — slot 0 the zero state, never written — plus the replay inputs by rid and the tree parents' states; the zeroing on init, the pop/give walks with the never-zero/never-negative guards), **`Kv`** (the [KVH, capacity, HD] pair), **`Pending`/`Compaction`** (the forward's stored state and the kept tree path's rows), **`Cache`** (the per-stream KV backbone + draft head, the Mamba slot, the replay map's iota reset, the advance/commit walks with their asserts, the release returning every slot/rid), and **`Scratch`** (the forward's ~40 activation slabs at the exact sizes — MP the 16-padded rows, pairs max(rows·K, 8), the tree walk's planes, and `part` at `part_cols` — with **`split_k`** (upstream forward.zig:329) riding along). **Live gate**: `the_lightning_pool_walks_its_slots` over the pinned Lightning config — the pool's sizes, the slot/replay-id pop-give round trips, and the cache's advance→pending→commit walk. |

Gates: Mac 599 / 0 (the state walk live), box 483 / 0. Clippy clean on nemotron.

## Ported (Phase 2, one-hundred-forty-first tranche — the Nemotron weights)

The lane-tiled loader with the tile jobs' worker threads.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/weights.zig` | 498 | `crates/nemotron/src/weights.rs` (macOS-gated) | **`Linear`** (the lane-tiled w/sbt pair + the no-tensor-units row layout), **`Adapter`/`Mamba`/`Moe`/`Attention`/`Mtp`/`Layer`/`Weights`** (the checkpoint tensors borrowed from the shards — CkTensor; the Layer variants boxed for the size difference, upstream's union storage matches), **`Builder`** (the typed/quantized checks with the why-reasons, the width gate naming another bits/group, the f32vec conv/A_log/D/dt_bias copies — unaligned-safe reads per the flashnext lesson, the conv_weight transpose, the linear/picked jobs, the pack_rows layout), **`Tile`/`run_tiles`** (the lane permutation words [n][g][8] → [n/64][g][n%64][8] with the sbt pairs; the port's disjoint &mut chunks over 8 workers stand for the shared slices' interior writes — each job's destinations are its own), **`fill`** (every tensor checked, the projections queued, the parts returned — the builder holds no weights), and **`load`** (fill → tiles_of → run_tiles → the Weights assembly). The MTP head's draft head rides `picked` over the draft vocabulary. The by-path `linears` registry rides the server tranche. |

Gates: Mac 598 / 0, box 483 / 0. Clippy clean on nemotron.

## Ported (Phase 2, one-hundred-fortieth tranche — the Nemotron config)

The 3.5 Lightning family's admission begins: the shape, the quantization walk and its reasons.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/config.zig` | 344 | `crates/nemotron/src/config.rs` | **`Config`** (the 64-layer hybrid shape: mamba/moe/attention kinds from hybrid_override_pattern or layers_block_type, the mamba heads/groups/state/conv, the attention heads, the MoE's routed/shared widths, the routed scaling, the dt clamp, the affine bits/group, the eos table) with **`inner`/`conv_dim`/`proj_dim`/`qkv_dim`/`slots`/`count`/`is_eos`**, **`read`** (dir/config.json with the why-log), and **`parse`** (the typed field walk, head_dim's default hidden/heads, the pattern-wins rule, the eos array, the time_step_limit, the quantization walk). **`quantization`** (the MLX quant_method/mode gates, the bits/group reads, the per-module walk) and **`module`** (the nn.quantize shapes: true/learned passes, a dict at the checkpoint's width passes, an empty dict/null/false fall to the unquantized refusal, a dict at another width names its own numbers, a non-affine mode names the mode — the port caught its own fall-through on the empty dict, the guard now rides the arm's body like upstream's `if (m.count() > 0)`), and **`learned`** (the Sliding Weights' bf16 leaves). **`check_shapes`** (the Lightning 30B-A3B pin). Both upstream tests mirrored over the pinned Lightning config: the eleven per-module admission/refusal blocks with their why-words, and the parse pins (3 layers, attention at 2, proj 10304, conv 6144, qkv 4608, slots 8, the eos pair, dt max inf). The CUDA engine's Config consumers ride the port's Clone (upstream's value copies) — the by-value walks became borrows at the read sites. |

Gates: Mac 598 / 0 (the config tests over the pinned Lightning config), box 483 / 0. Clippy clean on nemotron.

## Ported (Phase 2, one-hundred-thirty-ninth tranche — the prompt cache's budget from memory)

The cache fit's arithmetic, the macOS readings, and the live-caught bug.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `native/cache_fit.zig` | 99 | `crates/qwen27/src/cache_fit.rs` | **`Fit`/`fit`** (70% of RAM past the ready footprint less the 2 GiB margin; `gib` given and fitting kept, larger refused unless `over`, **no `gib`: the whole room** — the live-caught bug: the port's first pass took upstream's `else room` as 0, the 256G/172G pin caught it immediately), **`ram`** (sysctlbyname hw.memsize), **`footprint`** (proc_pid_rusage's rusage_info_v4 word 9, Metal buffers included), **`gibs`**, and the plan shape (the log lines and the why-text ride the server tranche). All three upstream tests mirrored: the 256G/172G default budget's ~5.2 GiB, the given-budget keeps/refusals with the 512G room, and the OS readings' live walk (RAM ≥ 8 GiB, footprint in (0, RAM)). |

Gates: Mac 596 / 0 (the fit tests over the live OS readings), box 480 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-thirty-eighth tranche — the Metal residency set and the idle keepalive)

The served model's wired buffers and the idle ticker that keeps them so.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `metal/residency.zig` | 38 | `crates/metal/src/residency.rs` (macOS-gated) | **`ResidencySet`** (add/remove/commit/requestResidency/allocatedSize/count over the retained id; the Drop releases). `metal/device.zig`'s **`residency_set`** (macOS 15's `newResidencySetWithDescriptor:error:` behind the responds gate — the port's `Device::residency_set` with the class/selector lookup through the ObjC registries) and the queue's **`addResidencySet`/`removeResidencySet`** + the command buffer's **`useResidencySet`** (`sync.rs`). |
| `metal/keepalive.zig` | 20 | `crates/metal/src/keepalive.rs` | **`Target`** (the queue + the sets one commit keeps wired) and **`tick`** (one command buffer touching every set, committed — the server's idle ticker). **Live gate**: `the_tick_touches_the_set` — a buffer joins a set, the set rides a command buffer, the tick commits it, and the set's count/bytes answer (skipping where macOS < 15 refuses the set). |
| `native/resident.zig` | 30 | *(next tranche)* | The family-side `Resident` set assembly (the model's shards + the runner's buffers + the drafter's states into one set) lands with the server's qwen27 wiring, on top of this ground. |

Gates: Mac 596 / 0 (the residency tick live), box 480 / 0. Clippy clean on metal.

## Ported (Phase 2, one-hundred-thirty-seventh tranche — the qwen27 host glue)

The runner's serial host, the drafter's attach and the prompt-cache snapshots.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `native/qwen27_host.zig` | 200 | `crates/qwen27/src/host.rs` (macOS-gated) | **`Qwen27Driver`** (the Driver trait's qwen27 arms: reset/prompt_chunk/decode_chunk through the session or the drafter, draw's greedy or the keyed sampler over the row's bf16 words at the fed offset, advance, `has_drafts`, `draft_batch` over one verified round with the stats' shape conversion, `draft_begin`, `fed`), **`Snaps`** (the prompt cache's snapshots over `snapshot.bytes/save/restore` — the runner's and the drafter's states in one pool), and **`Qwen27Host`** (open: the model's load, the runner over one stream at the capacity (min(max_position, 32768) — upstream's attach gate), the worker's start with the cache armed; submit/cancel/status; `enable_draft` — the busy gate, the drafter's open, the driver's attach). The raw pointers ride the port's bridge with the one-worker Send/Sync contract named (upstream's Host rides *Model/*Runner the same way). **The resident set and the enableCache walk ride the server tranche** (upstream's `cache_fit.budget` + `Resident.init` — the Metal residency tranche). |

Gates: Mac 594 / 0, box 480 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-thirty-sixth tranche — the serial host)

The serialized native worker over the engine api and the lane host's prompt cache.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/serial_host.zig` | 379 | `crates/lanes/src/serial_host.rs` | **The serial reference host whole** (the map's 1b-2 row): **`Driver`** as the port's trait (info/reset/prompt_chunk/draw/advance + the optional drafted walk as `draft_batch` + the **capability flag `has_drafts`** standing for upstream's `?*const fn` null check + `draft_begin` + `decode_chunk` + `fed`), **`Host`** (the worker thread with the 16 MiB stack, the 256-deep queue with the foreground-before-background insertion, the cancel between rounds, the status's rates, the closing drain), **`serve`** (the context/prefill gate, the unsupported-request refusal, the cache plan's rewind via `begin_rewind` when armed, the chunked prefill cut by `chunks`/`marks`/decode spans with the warm-yield to foreground arrivals, the prefilled event and rates, the warm return, the drafted-vs-plain branch, the plain draw loop with the stop check's `should_stop` and the keep-reply), **`keep_reply`** (the reply state's position check — upstream's "stands at" gate — and the cache's keep with `cache_modes::reply`'s spans), and **`serve_drafted`** (the begin hook, one verified round at a time, the malformed-batch guards — empty, over budget, a mid-batch eos — the stats accumulation, the stop/length finish). The engine-api types ride the engine crate's own (Request/Event/EventSink/Status/Stats/Reason); the `Logits`/`choose` pair stays upstream's spelling (the port's serial-host drawing rides the engine's keyed sampler directly). **Live gates**: `a_plain_reply_walks_the_host` (a fixed driver's prompt chunks, draws, the eos stop and the finished stats over the real worker thread) and the upstream `serial_host_test.zig` walks — the prompt cuts and queued resets, the queued cancel, and the reply's decode spans — ported in the two-hundred-twenty-eighth tranche, which caught the port's missing driver reset (serve's plan.from == 0 walk) and the missing finish-time counter clear; the drafted-batch walks (serial_batch_test's four) followed in the two-hundred-twenty-ninth, catching the phantom routing probe. |

Gates: Mac 594 / 0 (the serial host's walk live), box 479 / 0. Clippy clean on lanes.

## Ported (Phase 2, one-hundred-thirty-fifth tranche — the qwen27 lanes backend)

The lane core's Metal backend for one stream's DFlash2 trees.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `native/qwen27_lanes.zig` | 443 | `crates/qwen27/src/dflash/lanes_backend.rs` (macOS-gated) | **`Metal`** whole over the lanes crate's `Backend` trait: **`facts`** (the drafting shape — exact_width 16, mtp/speculate, drafts ≤ 15, draft_probabilities), **`attach`** (the one-stream gate at the runner's offsets), **`draw`** (the keyed sampler over the row's bf16 words, or the GPU argmax through the matcher's picks), **`commit_path`** (the observe + the plain `runner.keep` with the last row's logits to row 0, or the device keep), **`commit_device`** (the host-built keep metadata into the matcher's result, the taps' complete, the concurrent buffer over `keep_device` + the commit's taps/head, the failure latch, `complete_device_keep`), **`settle`** (the all-stayed keep), **`absorb`** (the gathered-count gate), **`tree_rows`** (the held-tree match's parents' shape), **`observe`** (the landing buckets by own log-probability), **`held_chain`** (the free function over tree+pending — the field borrows split), the **Backend impl** (prefill's chunked walk with the reset and the cancellation, first/queue's draws, verify's single-window round with the chain/tree/held arms and every row drawn, keep's commit_path, draft's absorb+propose at the position gate, probabilities' landing estimates, tree/release), and the lanes-error bridge (`to_lanes` + `From` — the family's words ride the Backend message). The measure/cost-cache walk rides upstream's cost cache (the port's lanes crate carries it; the timing tranche lands with the serve wiring). |
| *(the cost-cache note)* | | | `measure`/`timeWindow` are upstream's per-build timing over `lanes.cost_cache`/`cost_rule`; the port's lanes crate has both; the tranche wires them when the engine's serve path lands (the backend's costs stay empty until then, matching upstream's `window_costs` default). |

Gates: Mac 593 / 0, box 479 / 0. Clippy clean on qwen27 + core.

## Ported (Phase 2, one-hundred-thirty-fourth tranche — the qwen27 host's draft half)

The serialized host's draft helper over the target's runner.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `native/qwen27_draft.zig` | 93 | `crates/qwen27/src/dflash/draft.rs` (macOS-gated) | **`Draft`** whole: **`open`** (the slots gate, the drafter's load, the attach), **`attach`** (the runner/target binding check, the capture flag and tap ids saved, the takeover, the generation built, **both restored when it refuses** — upstream's exact errdefer), **`reset`** (the runner's slot reset + the drafter's context reset, `first_batch` again), **`prompt_chunk`/`decode_chunk`/`advance`** (the generation's walks with the first_batch flag on the last chunk / every token), **`batch`** (the zero-budget empty batch, one verified round via `run_round(remaining, 15, eos, !first_batch)`, the malformed-batch guards — empty, over budget, verified < rounds — and the serial host's stats shape: rounds/drafted/accepted/min_rows), and the **Drop** (the capture and taps restored, the model dropped when owned). The generation holds the model's raw pointer (the port's bridge; the caller's box stays the owner, `std::ptr::read` documented in place). |

Gates: Mac 593 / 0, box 479 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-thirty-third tranche — the qwen27 qualify gate's host half over the real 27B and drafter)

The pinned checkpoints landed, and the family's admission runs green over them.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/model.zig` (supported, live) | 79–94 | `crates/qwen27/tests/qualify.rs` | **`the_real_27b_passes_supported`** — the pinned `TensorFold/Qwen3.8-27B-MLX-4bit` (15.0 GiB, downloaded to `/Volumes/llm/tensorfoldrustmodels/qwen27-4bit`) parses and passes `supported`'s whole shape/schedule/format walk over its real config.json: the 5120/17408/64/248320 shape, the every-4th-attention schedule, the affine 4-bit group-64 declared format and every per-tensor quant override. **`the_real_drafter_binds_the_target`** — the pinned drafter `z-lab/Qwen3.8-27B-DFlash2` (3.6 GiB, `/Volumes/llm/tensorfoldrustmodels/dflash2`) parses and its hidden/vocab/target_layers bind this target (upstream dflash/runtime_model.zig's load checks). Both gated on `QWEN27_MODEL_DIR`/`QWEN27_DRAFTER_DIR`; the checkpoints live where the user named. **The full engine gate (load → generate → golden vs the Zig binary) is the next tranche**: the 27B at 15 GiB may fit this Mac through Metal's mapped paging where FlashNext's 147 GiB could not. |

Gates: Mac 593 / 0 (the qualify pair green over the real checkpoints), box 479 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-thirty-second tranche — the Kimi K3 family root)

The module index's aggregate — the family's host surface is complete.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/kimi_k3/kimi_k3.zig` | 19 | `crates/kimik3/src/lib.rs` (the family root) | The **`refAllDecls` aggregate mirrored**: the host modules (config/parallel/store) and the macOS arm (kernels/shards/weights/prepare/state/round/experts/layer/forward). **Not a family file upstream**: the K3 engine entry (the model's load and the serve wiring) folds into main.zig's runner — the serve tranche carries it, like the other families' engine roots. |

Gates: Mac 591 / 0, box 478 / 0 (the box gate caught the family root's ungated store reference — the store module is Metal-bound; gated). Clippy clean on kimik3.

## Ported (Phase 2, one-hundred-thirty-first tranche — the Kimi K3 prepare, forward and parallel)

The interleaved copies, the pipeline stages, and the split plan — the family's host surface is whole.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/kimi_k3/prepare.zig` | 64 | `crates/kimik3/src/prepare.rs` (macOS-gated) | **`Owned`** (the prepared buffers' list + the byte count) and the one-time copies: **`layer`** (every projection of the layer by kind — the KDA's eight, the MLA's five (not kv_b, which the MLA kernels read as stored), the dense's three, the MoE's six — over one serial command buffer), **`head`** (the LM head only; the embedding is read by rows as stored), and the `one`/`run` walk (the NotAProjection gate at rank 2 / bf16 / K%64, the fresh buffer, the `interleaved` launch, the ref's swap, the failure check). The tensor pointers ride the port's raw-tensor list (upstream's []*Tensor aliasing through the layer). |
| `families/kimi_k3/forward.zig` | 49 | `crates/kimik3/src/forward.rs` | **`Taps`** (the drafter's per-layer prefix-sum planes; DSpark [7, 23, 51, 67, 83] and DFlash2 [19, 37, 66, 78, 90] pinned by the port's test) and **`Stage`**: the round's rows through the stage — the embedding on stage 0 (NoEmbedding refused), the layers in [first, last), the tap adds at the named layers into the plane j·rows_max·hidden, and the head + greedy on the last stage. |
| `families/kimi_k3/parallel.zig` | 94 | `crates/kimik3/src/parallel.rs` (host math, no Metal) | **`Split`/`Sync`/`Part`/`Plan`** (the share arithmetic — earlier ranks take the remainder; kda/mla heads, the shared/dense columns in 32-wide units, the vocab rows, the expert sets, ownsLayer) and **`RULES`** (the twelve weight-split/sync entries of the cluster's K3 map). The upstream shares test mirrored (the unit-coverage walk over tp 1/2/3/4/8; the rank-3 expert [672, 896) and shared-col [4608, 6144) pins). |

Gates: Mac 589 / 0, box 477 / 0. Clippy clean on kimik3.

## Ported (Phase 2, one-hundred-thirtieth tranche — the FlashNext qualify gate's host half and the alignment bug it caught)

The pinned checkpoint landed, the live gate ran, and it caught a real port bug.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| *(the real checkpoint)* | | `crates/flashnext/tests/qualify.rs` | **The qualify gate's host half**, over the pinned `TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP` (downloaded to `/Volumes/llm/tensorfoldrustmodels/flash-next-6bit`, 147.2 GiB, 30 shards, `model_type qwen4_exp`, affine 6-bit group 32 — exactly the loader's format): **`the_real_checkpoint_passes_admission`** (load_admission's check over the real config/index — green here) and **`the_pack_build_matches_the_zig_binary`** (the port's pack build vs the Zig binary's `zig-pack` beside the checkpoint, the three packs' sha256s equal; gated on `FLASHNEXT_MODEL_DIR` + the Zig binary, and on the machine's RAM — the build holds every blob resident upstream's own shape, so 147.2 GiB needs the big Mac; this 16 GiB Mac skips with the notice). **The full engine qualify (load → generate → golden) is the big-Mac gate too.** |
| *(the alignment bug the gate caught)* | | `crates/flashnext/src/pack.rs` | **The pinned checkpoint's shards sit at odd byte offsets** (the header is 17,713 bytes; the data region starts 1 mod 8 — every tensor's host read is misaligned). Upstream reads through `std.mem.bytesAsSlice(u32, ...)` on ARM64 in its optimized build (hardware-unaligned loads); the port's `from_raw_parts` casts correctly refused. **The fix is architecture, not accident: every host-side checkpoint read is now unaligned-safe by construction** — `norms_around_one`, `tile_weight`, `pack_scales`, `centered_scale`, `ple_starts`, both conv-slice writers (chunked little-endian reads; the fresh outputs written through `to_le_bytes` copies), and the tests' own views. All 42 pack tests re-green; **the port's pack build is now correct on any alignment where upstream was only correct by hardware grace.** The engine's own host reads (the loader's repack and ple tables over `checkpoint_metal`'s `host::<T>()`) carry the same exposure — the big-Mac engine gate's tranche fixes them the same way before it can run. |

Gates: Mac 587 / 0 (the qualify tests included — admission green, the pack parity's big-Mac skip named), box 477 / 0. Clippy clean on flashnext + kimik3.

## Ported (Phase 2, one-hundred-twenty-eighth and -ninth tranches — the Kimi K3 round scratch, experts and layer)

The round's slab, the routed experts' interface, and the decoder layer's walks.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/kimi_k3/round.zig` | 125 | `crates/kimik3/src/round.rs` (macOS-gated) | **`Segment`** (a slot's drafted window or prompt chunk), the **`Scratch`**'s 41 buffers at the exact sizes (the 32-row tiles R, the KDA segs/MLA rows records, the prefix/blocks residual slabs, the KDA proj/fa/f/braw/g2/y walks, the MLA qa/qan/q/kv/qlat/partial/olat, the router's rlogits/tids/tw/slots/nslots/pairs/where, the latent MoE's lat/act/xout/ysum/ynorm/up, the shared GLU's sact/sh, the dense's dact, the logits/tokens, and `part` at `part_floats(rows_max)`), **`load`** (the rows/tokens agreement, the window's log_rows and the context's max_ctx gates, each segment's KdaSeg with the commit flag and each row's MlaRow slot/position), and the whole-buffer `ref_of`. |
| `families/kimi_k3/experts.zig` | 52 | `crates/kimik3/src/experts.rs` | **The `Experts` trait** (the MoE's call: lat + tids/tw → ysum; the port's trait stands for upstream's vtable) and **`Local`** (experts [first, last) as whole groups of experts/8): the plan by expert, the gate|up walk with SiTU, the down walk, and the combine in the cluster's order — into the node's fp32 partials when present (the cluster adds the tree), else the bf16 sum. |
| `families/kimi_k3/layer.zig` | 129 | `crates/kimik3/src/layer.rs` | **`Ctx`** and the walks whole: **`residual`** (the boundary/flags matrix — res_delta|res_prefix, the layer-0 prefix reset, the block's append or delta — and the blocks-before arithmetic into resNorm), **`kda`** (the q/k/v into the 3W-strided proj, fa→f, b, g, the KdaWeights by address, the kdaRound over the segments, the o row back to delta), **`mla_args`/`mla`** (the q_a→norm→q_b, kv_a→cache, qlat, attend (the simdgroup fit), merge, g, uv, o), **`dense`** (the situ GLU + down), **`moe`** (the fp32 router logits, route_topk, the latent down, the experts' call, the norm+up, the shared GLU, the add), **`encode`** (the four-stage layer), and **`head`** (the output residual + the LM head's logits). |

Gates: Mac 585 / 0, box 477 / 0. Clippy clean on kimik3.

## Ported (Phase 2, one-hundred-twenty-seventh tranche — the Kimi K3 kernels)

The pipeline set and the launches over the byte-identical kimi kernels.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/kimi_k3/kernels.zig` | 335 | `crates/kimik3/src/kernels.rs` (macOS-gated) | **The argument records** (RowsArgs with the w_stride-0-means-K rule, ResArgs/NormArgs/RouteArgs/PlanArgs/XpArgs/KdaArgs/KdaSeg/KdaState/KdaWeights/MlaRow/MlaArgs/FillArgs/ExpertPtrs — the C layouts the kernels read), **the constants** (res_delta/prefix/append, seg_commit, mla_splits 16, fill_w/one/u8/e8, ROW_BLOCKS {1,2,4,8}, mma_rows 16, part_floats' 8·rows₃₂·16384), and **`Kernels`** (the pipeline set named k3_* over the kimi metallib — rows_bf16/rows_f32/glus at the four row blocks, the slice MMA and its two output kernels, the interleave, the norms, the add, the embed, the router/argmax/plan, the expert up/down at 1 and 4 rows, the combines, the KDA walk, the five MLA stages, the fills, the fp4 dequant, the mma peak): the launches whole — **`rows`/`rows_by`** (the MMA-vs-scalar choice at rows ≥ 16, the sliced path when K%256/N%64 tile), **`glu`/`glu_by`**, **`slice_partials`**, **`sliced`** (the 8-slice chunk walk over the part scratch — the glus' 8192 chunk, the plain 16384 — each chunk's MMA then its tree), **`interleaved`**, **`res_norm`**, **`rms_norm`**, **`add`**, **`embed_rows`**, **`route_topk`**, **`greedy`**, **`plan`**, **`experts`** (the down/up choice, the many-rows kernel at [1,4]), **`combine`** (the cluster's group order as [3]u32 at binding 6), **`kda_round`** (the state and weights records at 6/7), the **five MLA stages** (the attend's simdgroup fit over max_threads), the **`fill`**s, and **`dequant`**. The launches' shapes are upstream's, the `bind` helper too. |

Gates: Mac 585 / 0, box 477 / 0. Clippy clean on kimik3.

## Ported (Phase 2, one-hundred-twenty-sixth tranche — the Kimi K3 state)

The per-kind arenas and the streams' positions.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/kimi_k3/state.zig` | 95 | `crates/kimik3/src/state.rs` (macOS-gated) | **`Limits`** (slots/log_rows 16/max_ctx 4096), **`Stream`** (pos + kept), **`KdaArena`** (the six caches: the state at heads·kda_dim²·f32, the conv window at (conv−1)·3sz·bf16, the four logs), and **`State`**: `init` (the per-kind arenas over the layer subset, then every slot's reset), `reset` (the zeroed state and conv window for the slot's extent), `kda_state`/`mla_cache` (the GPU addresses the launches read), `advance` (the commit-vs-kept walk with the kept≤rows assertion), and `buffers` (every cache for a residency set). `kernels.rs` gained **`KdaState`** (the C-layout pointer record). |
| `families/kimi_k3/kernels.zig` (KdaState) | 24 | `crates/kimik3/src/kernels.rs` | The launch ground's record. |

Gates: Mac 585 / 0, box 477 / 0. Clippy clean on kimik3.

## Ported (Phase 2, one-hundred-twenty-fifth tranche — the Kimi K3 weights and the experts' pointer table)

The weights by layer over the shards, the MXFP4 expert specs, and the GPU address ground.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/kimi_k3/weights.zig` | 174 | `crates/kimik3/src/weights.rs` (macOS-gated) | **`Kda`/`Mla`/`Dense`/`Moe`/`Layer`/`Head`/`Spec`** and the spec tables: **`layer_specs`** (every tensor of layer i by the config's kind — the four norms, the two residual projections [1, H], the KDA's q/k/v/g/o at kdaWidth, f_a/f_b, b_proj, the three conv1d f32 tensors, the scalars A_log/dt_bias/o_norm; the MLA's q_a/q_a_norm/q_b/kv_a_with_mqa/kv_a_norm/kv_b/g/o; the dense MLP's gate/up/down; the MoE's router/bias/routed down/norm/up and the shared trio), **`expert_specs`** (the six MXFP4 tensors of expert e: w1/w3 [inter, latent] and w2 [latent, inter] in weight_packed u8 [rows, cols/2] + weight_scale u8 [rows, cols/32]), **`head_specs`**, **`layer`** (the six common fetches, the kind's 14/8 fetches with the A_log's head-count gate, the dense return, the MoE's eight fetches + the expert pointer table — experts [first, last) written by address, the table zeroed first), **`head`**, and **`layer_bytes`** (the dense and per-expert byte walks). The comptime struct walks became the port's field bags (KdaFields/MlaFields/MoeFields/HeadFields over the name/suffix tables); the unions are boxed (upstream's union storage matches). |
| `families/kimi_k3/kernels.zig` (Ref/ExpertPtrs/addr/constants) | 6–13, 29, 331–335 | `crates/kimik3/src/kernels.rs` | **`ExpertPtrs`** (the C-layout pointer record the table holds), **`addr`** (the buffer's GPU address + the offset), and the launch constants (res_delta/prefix/append, seg_commit, mla_splits, fill_w/one/u8/e8). The `Ref` rides store.rs (documented). |
| `metal/device.zig` (gpuAddress) | | `crates/metal/src/device.rs` | **`Buffer::gpu_address`** (the argument structs that carry pointers read it). |

Gates: Mac 585 / 0, box 477 / 0. Clippy clean on kimik3 + metal.

## Ported (Phase 2, one-hundred-twenty-fourth tranche — the Kimi K3 store and shards)

The named tensors and the no-copy checkpoint shards.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/kimi_k3/store.zig` | 68 | `crates/kimik3/src/store.rs` (macOS-gated) | **`Ref`** (the retained buffer reference with the `at` advance — upstream names it from kernels.zig; the port's kernels module grows with the launch tranches so the ref lives here first), **`DType`** (bf16/f32/u8 with the size table and the header parse), **`Tensor`** (ref + dtype + the 3-wide shape + rank: count/bytes, the column-parallel `rows` shard view, the dtype/shape gate), and the **`Source` trait** (upstream's anytype vtable — the checkpoint or synthetic test values). |
| `families/kimi_k3/shards.zig` | 116 | `crates/kimik3/src/shards.rs` (macOS-gated) | **`short_name`** (the language-model prefixes dropped, vision refused; the upstream test mirrored), **`Shards`** (`open` reads the index only — the weight_map's file partition and the short-name map; `load` maps a file whole on first use: the 8-byte-aligned header walk, the ≤3-rank entries, the offset/extent gates, then `Device::buffer_no_copy` over the mapping's pages — no copy; the `Source` impl's checked `get`; `buffers` for a residency set; the Drop's map/buffer pairing). The metal crate gained **`Device::buffer_no_copy`** (newBufferWithBytesNoCopy:length:options:deallocator: with no deallocator) and **`MappedFile`** (the read-only page-aligned mapping). |
| `metal/device.zig` (bufferNoCopy, MappedFile) | 91–157 | `crates/metal/src/device.rs` | The ground the shards ride (upstream device.zig:91 bufferNoCopy and :137 MappedFile). |

Gates: Mac 585 / 0, box 477 / 0. Clippy clean on kimik3 + metal.

## Ported (Phase 2, one-hundred-twenty-third tranche — the Kimi K3 crate's config)

The new family's crate and its text-model shape.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/kimi_k3/kimi_k3.zig` | 19 | `crates/kimik3/src/lib.rs` | The new workspace member; the root's surface grows tranche by tranche. |
| `families/kimi_k3/config.zig` | 133 | `crates/kimik3/src/config.rs` | **`Config`** (the defaults' 7168×93 text shape: the dense layer, 896 experts at topk 16, the latent MoE, the KDA 96×128, the MLA 96 over nope 128 + rope 64, the attention-residual block 12) with **`kind`/`is_moe`/`kda_width`/`q_head`/`blocks_before`/`count_kind`/`kind_index`** and **`default_full`** (layers 4, 8, …, 92 plus the last, 1-based). **`parse`** (the text_config's integer/float pairs, `shared_inter` from num_shared_experts, the linear_attn_config's heads/dim/kernel/lower-bound/full-attention list, the >128-layer refusal). The upstream defaults test mirrored (69 KDA + 24 MLA, the layer pins, the dense index 23, blocks 8). |

Gates: Mac 584 / 0, box 476 / 0. Clippy clean on kimik3.

## Ported (Phase 2, one-hundred-twenty-second tranche — the qwen27 and dflash family roots)

The module indexes' test aggregates.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/qwen27.zig` | 54 | `crates/qwen27/src/lib.rs` (the family root) | The module index already rode the crate's lib.rs; the **test aggregate** is mirrored: the host modules (config/affine/projection/round_plan) and the macOS arm (glue/state/model/attention/prompt_glue/prompt_state_gpu/simd_attention/snapshot/session). **Phase 3**: core's gpu_profile (dropped like GLM's), ane_mlp (208). gdn_test's tests ride gdn_plan/gdn_contract's mirrored set (T83); weights_test rides tests/weights.rs. |
| `families/qwen27/dflash/root.zig` | 22 | `crates/qwen27/src/dflash/mod.rs` (the dflash root) | The **test aggregate** mirrored: the host modules (config/weights/operators/session/selector) and the runtime arm (runtime_head/runtime_frame/runtime_model/round_gpu/generation). execution_test rides tests/dflash_exec.rs (T120). |

Gates: Mac 583 / 0, box 474 / 0 (the box gate caught the dflash root's ungated session reference — macOS-gated upstream too; gated). Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-twenty-first tranche — the qwen27 snapshot pool)

The prompt states' one-pass blit save/restore.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/snapshot.zig` | 90 | `crates/qwen27/src/snapshot.rs` (macOS-gated) | **`State`** (the private GPU buffer, the position, the bytes, the drafter's committed end), **`ring_bytes`** (the pending ring's wrap), **`bytes`** (the pool's state+conv slabs per layer + every cache's per-head visible rows at 256·2 + the drafter's ring), **`parts`** (the committed spans via the pool's `committed_span`, the caches' per-head parts with the stride-0 capacity fallback, the drafter's pending), **`copy`** (the 4-byte alignment and total-size gates, then one blit pass on the model's queue with the failure check), **`Runner::save`** (the mark gates — at 0, the failed/active rounds, the offsets and the drafter's committed end — then the private buffer and the copy in), and **`Runner::restore`** (the size/capacity gates, the slot reset, the drafter's reset, the copy out, the offsets and the committed end back). The metal crate gained **`OwnedBlit`** (the retained buffer's blitCommandEncoder + `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:` — the same autoreleased-encoder rule the compute path names) and **`Buffer::id`** (the blit copies' and the alias checks' identity). |

Gates: Mac 579 / 0, box 474 / 0. Clippy clean on qwen27 + metal.

## Ported (Phase 2, one-hundred-twentieth tranche — the dflash execution's fake-operator tests)

The forward schedule's proof over a Fake Ops adapter and the toy shard.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `dflash/execution_test.zig` | 299 | `crates/qwen27/tests/dflash_exec.rs` (macOS-gated) | **The Fake Ops adapter** (the counters, the branch-parity/anchor-shift/attention-order/mask checks, the injected append failure, the wrong-dtype view) and **all nine tests mirrored**: the five-layer schedule's counts (20 convolutions, 5 attends, 5 appends, 1 commit, the mask anchor at 1, the ids and positions walks), the staged-vs-split paths' identical trees (one stage, no second commit), the append failure's abort-before-advance, the unqualified preparation and wrong-dtype refusals, the selector's parent-conditioned descendants with the shifted verify root, the forward sink's checked views without readback, the normalized sibling ties' candidate order, the runtime blocks 2..=16's preserved block-8 geometry with the bad-block refusals, and the tiny conditional scores' collapse. The fixture `Store` gained the codebook `patch` seam (upstream writes the shard's tensors post-load; the port patches the shard's bytes before the graph borrows them). |

Gates: Mac 579 / 0, box 474 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-nineteenth tranche — the tree commit's GPU ops, the round matcher and the generation)

The verified round's GPU keeps, the drafter's matcher, and the generation loop.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tree_commit_gpu.zig` | 81 | `crates/core/src/tree_commit_gpu.rs` (macOS-gated) | **`Meta`/`Taps`/`Head`** (the C-layout records) and **`Ops`** (tf_round_keep_metadata/tf_round_keep_taps/tf_round_keep_head over the byte-identical kernel, already in kernels/metal/core): **`metadata`** (the keep bases/rows/map view checks with the pairwise distinctness, the `map` flag at binding 5), **`taps`** (the accepted rows' gather out of the tap planes), and **`head`** (the accepted rows' logits over the final rows). |
| `dflash/round_gpu.zig` | 44 | `crates/qwen27/src/dflash/round_gpu.rs` | **`Matcher`** (the five scratch buffers — ids/parents/picks/eos/result — and the tree-round ops): **`encode`** (the ≤16-row shape checks, the host uploads, the argmax then the verified-tree match, both fenced), **`read`** (the result's readback through `tree_round::decode`, the ok-status gate), and the result-buffer accessor. |
| `decode_round.zig` (keepDevice/completeDeviceKeep, deferred at T106) | 196–228 | `crates/qwen27/src/decode_round.rs` | **`keep_device`** (the single-window/≤16-row/fingerprint gate, the metadata upload, the GPU keep-metadata walk, the pool's commitScan/commitPublish per layer, the attention layers' `admit_device_keep` + the keep-map metadata + the attention keep) and **`complete_device_keep`** (the accepted path's offset, the active round cleared). The runner's read seam gained the generation's accessors (model_ptr/hidden/target_layers/device/queue/glue/taps walks/logits_ref/fail/eos_list). |
| `dflash/generation.zig` | 197 | `crates/qwen27/src/dflash/generation.rs` | **`Generation`** whole: **`init`** (the binding's pointer/slots/hidden/layers checks, the runner's capture-taps on, the drafter's tap ids into the runner's taps, the kept/taps scratch, the matcher and the commit ops), **`absorb`** (the path's taps through the runner's gather into the drafter's ring, the committed-end agreement), **`advance`/`prompt_chunk`/`decode_chunk`/`prefill`** (the target session's walks plus the identity-path taps), **`accept`** (the taps' complete, the concurrent command buffer — the matcher and keep fence their own dependencies — the matcher's encode, `keep_device`, the commit's taps/head walks, the wait, the readback, `complete_device_keep`, the drafter's absorb; the failure latch), **`run`/`run_batch`/`run_round`** (the gates, the greedy pending, the tree's propose/verify/round/accept, the empty-draft refusal), and the runImpl loop (the budget/eos cuts, the capacity guard, the offered-node clamp, the accounting). The upstream tree-round test mirrored (the verified non-prefix continuation across the budget boundaries). |

Gates: Mac 570 / 0, box 474 / 0. Clippy clean on core + qwen27.

## Ported (Phase 2, one-hundred-eighteenth tranche — the tree round's contracts and GPU ops)

The target round's deterministic picks and verified-tree decode the drafter's generation rides.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tree_round.zig` | 193 | `crates/core/src/tree_round.rs` | **`Pick`/`Argmax`/`Match`/`Result`** (the C-layout records; the port names the record `RoundResult` — std's Result is in scope) with **`Status`** (ok/nonfinite/bad_tree/bad_pick) and **`Stop`** (bonus/length/eos/invalid), `check_argmax`/`check_match`, **`row_argmax`** (the deterministic bf16 pick: the first maximum wins, the three nonfinite masks invalidate the row), **`oracle`** (the verified path down the picks, the emitted tokens, the budget/eos cut, the bonus continuation and its pending token, the bad_tree/bad_pick/nonfinite invalid results), and **`decode`** (the guards that pin the kernel's bytes: the flags/counts/paths' full walk — the status-stop agreement, the bonus↔pending pairing, the strict path monotonicity and vocab bounds, the zeroed unused storage). All four upstream tests mirrored (the unconsumed terminal row, the tie order and the shape refusals, the bonus/eos/zero-budget walks, the 12-malformed-result table). |
| `core/tree_round_gpu.zig` | 58 | `crates/core/src/tree_round_gpu.rs` (macOS-gated) | **`Ops`** (tf_round_bf16_argmax + tf_tree_round_match over the byte-identical kernel, already in kernels/metal/core): `argmax` (the bounds/alignment/alias checks, rows groups of 256) and the verified-tree `match` (the eos-presence/shape agreement, the result's exclusive-buffer walk, one threadgroup). |

Gates: Mac 570 / 0, box 470 / 0. Clippy clean on core.

## Ported (Phase 2, one-hundred-seventeenth tranche — the dflash runtime model)

The drafter's model: checkpoint, backend, graph, session and the committed-tap ring.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `dflash/runtime_model.zig` | 143 | `crates/qwen27/src/dflash/runtime_model.rs` (macOS-gated) | **`Model`** whole: **`load`** (the python_q4g64 refusal, config.json's parse, the target binding's hidden/vocab/target_layers checks, the Metal checkpoint over `shard_files` + `add_file`, the `Backend::init`, the graph over the drafter's checkpoint with the target's embed/head bindings, the `prepare()` under prepared_q4_reference, the pending ring at window·tapWidth·2, the `Session::init`, and the Preparation with `affine4::signature`), **`reset`**, **`absorb`** (the committed taps into the pending ring's wrap), **`flush`** (the begin shift to the window, then ≤128-row `frame.borrow` + `session.absorb` walks until the committed end), **`set_tree_block`**, and **`propose`** (the options/ready gates; the in-window shortcut: borrow the pending rows and `absorb_tree_block`; else flush, `first_draw`, `tree_block`). `load_graph` resolves through the Metal checkpoint (the port's `weights::load_with` takes the resolver upstream's Source vtable was; the graph tensors' bytes ride the Metal buffers so `Backend::weight`'s pointer match holds; the shapes leak once per name under the keep-open contract, documented). `binding` validates the target's embed/head through the qwen27 checkpoint's `validate` and carries the same keep-open transmute the module names. |

Gates: Mac 566 / 0, box 470 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-sixteenth tranche — the dflash execution dataflow and session)

The five-layer draft dataflow over the Ops protocol, and the drafter's host session.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `dflash/execution.zig` | 167 | `crates/qwen27/src/dflash/execution.rs` (macOS-gated) | **The dataflow whole**: the checked wrappers (`project`/`norm`/`rotate`/`convolve` — the shape/dtype gates over the Ops results), **`append`** (the committed taps' transaction: the context checks, `context_begin`, the fusion+hidden_norm projections then per-layer key/value rotates into `context_append`, the commit or the abort+release), **`append_block`** (append then the block's forward in one frame — stage, encode, lattice, the completed abort clearing the stage mark), **`encode`** (the five-layer walk: embed over the mask ids, per layer the attention conv, the q/k/v rotations, the merged-context attention, the o conv with the residual, the post norm, the mlp conv, the swiglu, the down conv; the mask rows, the final norm, the head with the logits/token-id checks, the hidden projection), **`forward_to_block`/`forward_to`** (the Consumer as `&mut dyn FnMut(u64, Output, &Config)`), **`forward_block`/`forward_given`/`forward`** (the lattice returns; `given` seeds positions after the anchor). |
| `dflash/session.zig` | 92 | `crates/qwen27/src/dflash/session.rs` | **`Session`**: **`admit`** (the tap-ids/dtype/contiguity/target-end checks, the window crop), **`absorb`** (the append + the context advance + ready), **`absorb_tree_block`** (one frame: append_block then `selector::propose`), **`first_draw`**, **`propose`** (the position gate then the execution forward), **`tree_block`**, **`tree`**. All three upstream tests mirrored (the admission's pending/future refusals, the window crop's begin/end, the wrong-tap/dtype refusals). |

Gates: Mac 566 / 0, box 470 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-fifteenth tranche — the dflash runtime backend, context and lattice)

The drafter's adapter: workspace, rolling caches, the prepared/tiled q4 maps, and the context machine.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `dflash/runtime_backend.zig` | 189 | `crates/qwen27/src/dflash/runtime_backend.rs` (macOS-gated) | **`Backend`** whole: `init` (the draft primitives, the shared attention over the config's heads/dims/window+16, the top-k ops, the restacked head, the per-layer rolling caches), **`prepare`** (tensor units: every checkpoint `.weight` bf16 [n%32, k%64] through `affine4::prepare` → the lane `Adapter` under the RegOrder, keyed by the tensor's data pointer; the `linear_count` coverage gate) and **`prepare_tiled`** (no tensor units: the same prepared words onto simdgroup-matrix tiles — **`Tiled`**), **`cpu`** (a Metal tensor as host bytes), **`weight`** (the checkpoint tensor behind a borrowed host view, by pointer/len/dtype), **`encoder`** (the failure gate, the epoch require, the op count, the part commit every 40 — the callers take `frame.encoder()` after their allocs; the port names the side-effect walk `encoder` and the borrow accessor `Frame::encoder`), and **`copy`** (128-row unstack chunks). The **Ops trait impl** for the primitive half mirrors runtime_callbacks.zig's vtable functions: `project` (bf16_reference over the primitives' linear; tiled over the simdgroup tiles; prepared over the lane adapters in 16-row windows), `norm`, `embed` (the target's embedding into the frame), `conv`, `rope` (positions into the frame), `swiglu`, `mask_rows` (the frame add over the offset view), `head` (the target's quant walk + the token-id map view), and `lattice` (the top-k encode, the frame finish, then the readback). The context machine's entries delegate to runtime_context. Upstream's error namespace is the port's selector `Error` (the runtime refusals added; `From` conversions carry the frame/backend errors). |
| `dflash/runtime_context.zig` | 132 | `crates/qwen27/src/dflash/runtime_context.rs` | **The context machine over `&mut Backend`**: `begin` (the failed/no-transaction/context-match gate), `append` (the per-layer one-shot, the kv shape checks, the contiguous positions, the ≤16-slot `append_kv` walks with barriers), `ready`/`commit` (the full-coverage + window math, the frame finish, the failure latch), `stage` (the context advances, the frame stays open), `abort` (the staged/committed pair's failure rules), `gather` (the rolling window's wrap into the output), **`attention`** (the merged k/v of the context rows + the query keys, the sliding `fill_mask`, the shared attention's encode at 1/√head_dim), and **`fill_mask`** (the host byte mask). The upstream sliding-window test mirrored over {0,1,63,2047}×{8,16}. |
| `dflash/runtime_lattice.zig` | 35 | `crates/qwen27/src/dflash/runtime_lattice.rs` | **`read`**: the completed-frame gate, the topk/hidden view checks, the optional token-id remap, the packed `bf16_topk::Row` decode per row, the projected values' bf16 reads, and the lattice's check. |

Gates: Mac 563 / 0, box 470 / 0 (the box gate caught the From conversions referencing the macOS-gated runtime modules — gated). Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-fourteenth tranche — the dflash runtime head)

The target head's draft-vocabulary spans, restacked.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `dflash/runtime_head.zig` | 97 | `crates/qwen27/src/dflash/runtime_head.rs` (macOS-gated) | **`SPANS = [[0, 98304], [248032, 248320]]`** + **`WIDTH = 98592`** (the whole-tile draft vocabulary) and **`Head::init`**: any non-248320 head rides unchanged; the draft head checks the tile/group and the raw path's 4-bit g64, then restacks the words, the raw path's scales/biases (validated again), the packed path's pairs (per group, per span), and the column→token-id map. The upstream span test mirrored. |

Gates: Mac 562 / 0, box 470 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-thirteenth tranche — the draft's core ground: affine4, the lane adapter, shared attention)

The prepared-q4 machinery and the shared-context attention kernels the DFlash2 backend composes.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/affine4.zig` | 120 | `crates/core/src/affine4.rs` | **`Prepared`** (n/k/words/scales/biases), **`as_float`/`as_bf16`** (the round-to-nearest-even bf16 pair), **`prepare`** (the shape/finite gates, then the same contiguous-group worker decomposition as upstream — each thread takes `[w·per, min(len, (w+1)·per))` over disjoint slices, so every byte matches one serial pass), **`groups`** (each group's 64 inputs to one scale/bias and eight low-bit-first words — the bias-from-the-larger-magnitude-endpoint rule, the negative scale, the exact-zero fold, the clamped round), and **`signature`** (sha2 over the module's own source — the port hashes its own file; upstream hashes affine4.zig — documented). All three upstream tests mirrored (the pre-checks, the threaded-equals-serial byte walk over a 64×4096 fill, the constant-group pins 0xb3d7/0x3d89/zero). |
| `core/affine4_lane.zig` | 31 | `crates/core/src/affine4_lane.rs` (macOS-gated) | **`Adapter`**: the lane `Layout` (bits 4 group 64, the caller's sk, cooperative when no order / reg when ordered), the pack into the two buffers, the optional `RegOrder.run` rewrite, and the `lane::Projection` build + encode. Upstream's `cpu` re-export is a path (the port names it directly). |
| `core/shared_attention.zig` | 177 | `crates/core/src/shared_attention.rs` (macOS-gated) | **`Shape`/`Output`/`Rope`** + `validate` (the grouped-query and rotary bounds), **`source`** (the TF_QH/KVH/D/RD/INTERLEAVED/OUT defines over the byte-identical kernel), and **`Attention`** (tf_shared_lane_attention/tf_core_decode_attention/tf_lane_rope/tf_lane_append_kv with the simd-32 shape check): **`encode`** (the ≤16-row mask-addressed walk, the five checks and four disjointness refusals, rows×heads groups of 32), **`ordinary`** (the one-sequence all-visible decode, exactly the shared row's arithmetic), **`rotate`** (positions u32[rows], frequencies f32[rd/2], bf16 x/y, elements threads over 128), and **`append_kv`** (≤16 unique slots, prepared K + raw V to their physical slots, the slots as setBytes). The upstream shape test mirrored. |

Gates: Mac 561 / 0, box 467 / 0. Clippy clean on core.

## Ported (Phase 2, one-hundred-twelfth tranche — the dflash runtime frame)

The drafter's epoch-guarded scratch pool with its fenced part commits.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `dflash/runtime_frame.zig` | 132 | `crates/qwen27/src/dflash/runtime_frame.rs` (macOS-gated) | **`Frame`** whole: **`begin`** (the busy/epoch-0x7fffffff guards, the external view's epoch window, the cursor and entries reset, the serial command buffer), **`part`** (the lazy fence — update on the open encoder, end/commit, the part buffered, the next encoder waiting on the fence; 8 parts max), **`finish`** (the final commit+wait, every part's wait and failure check), **`release`** (the open encoder ended, the committed parts waited), **`require`**, **`add`** (the view handle = epoch<<32 | index, the shape/dtype check, the overflow-checked byte walk, the buffer bounds), **`alloc`** (the pool's cursor reuse/grow, the square stride), **`ref_`** (the external high-bit path and the epoch/index/contents checks), **`borrow`** (the between-rounds caller buffer, the high-bit handle, the epoch+1 window), and the port's `Ref` (an owned retained-handle form — upstream re-exports `core.draft_ops.Ref`; the port's borrowed launch-site Ref is documented in both places). **Live gate**: `the_frame_walks_its_round` — borrow between rounds, the epoch walk, the pool slots, the fenced part, finish, release, the busy refusal. |

Gates: Mac 557 / 0, box 467 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-eleventh tranche — the dflash operators' protocol)

The adapter records and the Ops trait the runtime frame implements.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `dflash/operators.zig` | 91 | `crates/qwen27/src/dflash/operators.rs` | `Preparation`/`View`/`Lattice` already rode the selector's host contracts (T88); this module adds the **remaining records**: **`Head`** (logits + the optional token-id remap view), **`Context`** (cache/begin/end), **`Norm`** (weight tensor + eps + heads default 1), **`Rotary`** (positions slice + theta), **`Conv`** (dynamic view + base tensor + branch/group/block/residual), **`BlockMask`** (all_slots), **`Attention`** (context + config + layer + the query/keys/values views + positions), and the **`Ops` vtable as a trait** — begin/release, project, norm, embed, conv, rope, attention, swiglu, mask_rows, head, the readback lattice, and the context machine (begin/append/commit/stage/abort; stage commits without finishing the frame, its later ops reading the appended rows behind their fences). The upstream tests mirrored over the port's Preparation/View (the unqualified default's refusal, the dtype/width cast refusals — the checkpoint's `Tensor` re-export made public where the records need it). |

Gates: Mac 556 / 0, box 465 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-tenth tranche — the draft ground: bf16 top-k and the draft primitives)

The DFlash2 runtime's foundations: the exact top-k contracts and the five borrowed-buffer primitives.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/bf16_topk.zig` | 76 | `crates/core/src/bf16_topk.rs` | **`Params`/`Entry`/`Row`** (the C-layout records the kernel writes; MAX_ROWS 16, MAX_K 16, `INVALID_TOKEN`), `check`, **`before`** (score first, then the lower token), **`oracle`** (the insertion-sorted CPU oracle with the three nonfinite masks — NaN 1, +inf 2, −inf 4 — and the no-entries nonfinite row), and **`decode`** (the guards that pin the kernel's bytes: the count/finite/low-16-bits-zero/ordered/unique walk, the trailing INVALID_TOKEN/zero-score scan, the NonfiniteTopK raise). All three upstream tests mirrored (the tie order with signed-zero bits pinned; the mask aggregation; the 8-row malformed-result table). |
| `core/bf16_topk_gpu.zig` | 38 | `crates/core/src/bf16_topk_gpu.rs` (macOS-gated) | **`Ops`** (tf_bf16_topk + tf_bf16_topk_max over the byte-identical kernel source, already in kernels/metal/core) and **`encode`** (the shape/bounds/alignment checks, the overlap aliasing refusal, the k==1 max-pipeline choice, rows groups of 256). |
| `core/draft_ops.zig` | 139 | `crates/core/src/draft_ops.rs` (macOS-gated) | **`Ref`** and the five ABI records (**`Linear`/`Norm`/`Conv`/`Rope`/`Activation`** with upstream's field defaults carried as `new` constructors — round_normalized 1/eps 1e-6, group 16/block 8, theta 1e7, rounding 0), **`Ops`** (tf_bf16_linear/tf_draft_rms/tf_dynamic_conv2/tf_full_rope/tf_draft_swiglu over draft_ops.metal), the five launches (the span/refs/alias walks upstream encodes, the conv's residual passthrough at buffer 3), and the shape guards (`check_linear`/`norm_threads`/`check_conv`/`check_rope`/`check_activation`). The upstream guard test mirrored. |

Gates: Mac 554 / 0, box 458 / 0. Clippy clean on core.

## Ported (Phase 2, one-hundred-ninth tranche — the qwen27 prompt ABI and glue)

The prompt chain's contracts, the strict-fp32 fold, and the two kernel holders.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/prompt_state.zig` | 60 | `crates/qwen27/src/prompt_state.rs` | **`Conv`/`Recur`** (the C-layout ABI records with the pad fields), `check_conv`/`check_recur` (the row/channel/tap/stream bounds and the u32-extent gate), **`canonical`** (the 32-partial binary tree) and **`packed_fold`** (the four 8-lane roots' pair folds) — both tests mirrored: the 64-seed bit-equality of the folds (Rust's f32 is strict like `@setFloatMode(.strict)`) and the ABI sizes/bounds. |
| `families/qwen27/prompt_state_gpu.zig` | 38 | `crates/qwen27/src/prompt_state_gpu.rs` (macOS-gated) | **`Kernels`** (conv + recur): the two launches over the checked records — the convolution (channels×rows×streams threads over 256), the recurrence (32×dv/8×nv·streams over (32,2)), each with its barrier. Upstream has no in-tree constructor for these pipelines (the prompt path's builder lands with its consumers) — documented in place. |
| `families/qwen27/prompt_glue.zig` | 50 | `crates/qwen27/src/prompt_glue.rs` | **`Mode`** (staged_bf16/precise_f32/divided_control), **`Product`/`Qk`/`Decay`** (the ABI records; `Qk`'s eps at offset 20 pinned), `product`/`qk` (the builders — the scaled Q/K epsilon `1e-6/dk`, the decode's per-head offsets and scales), and the three checks. Both upstream tests mirrored (the sizes/offset/bounds table; the product extents' refusals). |
| `families/qwen27/prompt_gpu.zig` | 71 | `crates/qwen27/src/prompt_gpu.rs` (macOS-gated) | **`Kernels`** (head_norm/product/silu/qk/decay): `rms` (the bf16 storage and threadgroup gates over glue's `head_threads`), `activation`/`convolution_activation` (the rechecked records, width·rows threads over 256), `normalized_qk` (heads×rows groups of 32), `gdn_decay` (rows·heads threads over 256). The upstream error set maps to glue_gpu's (the storage/group refusals); the constructor note rides prompt_state_gpu's. |

Gates: Mac 550 / 0, box 458 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-eighth tranche — the GLM checks and the family root)

The dev-time tools over the loaded engine, and the family's root aggregate.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/glm/checks.zig` | 226 | `crates/glm/src/checks.rs` (macOS-gated) | **The dev tools whole**: **`capture`** (the first window's every sublayer's input and output plus the logits into the arena's dump, the byte-exact file), **`trace`** (each call of a plain reply — prompt windows then single steps — appended per call), **`forced`** (the teacher-forced greedy agreement over `reply`'s tokens: the same count and the first mismatch), **`profile`** (a depth-draft round replayed `reps` times per knock-out mask — Class bits, Part bits under `parts`, the all-bits `none`, the median GPU seconds from the engine's span, the GLM_PROFILE_ROWS window), **`check_matmul`** (layer 0's KDA in-projection: the decode `qmv` vs the chunk path's `row_sums` + `dense` over the prompt path's scratch, the bf16 diff report), and **`profile_prompt`** (a prompt chunk's per-class medians over the prompt path's streams). The port's file writes are std::fs (upstream's fopen/fwrite); the engine's state reset/flip/mutators ride `pub(crate)` accessors (`reset_state` added; `u32s_mut` carries the documented `mut_from_ref` bridge upstream's raw pointers embody). **Live gate**: `the_checks_run_over_the_synthetic_engine` — a loaded 2-layer synthetic engine: the capture's byte count exact (`rows·hidden·2·(2+4·run) + rows·vocab·2`), the forced-agreement invariant (first None ⟺ every pick matched), and the engine still generating after the checks. |
| `families/glm/glm.zig` | 28 | `crates/glm/src/lib.rs` (the family root) | The module index already rode the crate's `lib.rs`; the **test aggregate** is now mirrored: `family_root::the_family_root_aggregates` (config/load_plan/mirror/generated/learned_pair/weights_fix + the core's affine_mm/copy_index/hc/moe_route/paced_read — upstream's `_ = module` list) and the macOS arm (state/ep; attn_check is tests-only, like upstream). **Phase 3**: ep_control.zig (388) rides the two-Mac fabric — ported in the two-hundred-twenty-second tranche; ep.zig's MCDMA struct and the engine's wiring followed (tranches 223-224). The GLM family is whole. |

Gates: Mac 546 / 0, box 458 / 0 (the box gate caught the family root's ungated core-module references — moe_route/affine_mm/hc/paced_read are macOS-gated upstream too; copy_index rides un-gated and is named in the Linux arm). Clippy clean on glm.

## Ported (Phase 2, one-hundred-seventh tranche — the qwen27 session over the runner)

The Session: prompts in chunks, the greedy head, and the fingerprint over the committed state.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/session.zig` (the Session half) | 7–82 | `crates/qwen27/src/session.rs` (macOS-gated) | **`Session`** over `&mut Runner` + the `reference_tree` flag: **`prefill`** (the capacity/offset gate, `kernels.prompt` around the chunks — `.last` head on the final chunk, `.none` otherwise), **`prompt_chunk`**, **`decode_chunk`** (no prompt flag), **`step`**, **`greedy`** (the failed/active/offset-0 gate, the frame's bf16 logits through `argmax`), **`fingerprint`** (sha2 over offset 0, every pool layer's committed recurrent + conv bytes, every KV cache head's visible prefix — head stride 256·capacity when strides are 0 — and the logits), and **`feed`** (the single-slot round; `advance` on the plain path, else `verify_head` + the 0..n keep path). The runner's fields ride accessor methods over the port's raw-pointer bridge (upstream reaches into the fields directly). **Phase 3 (unported)**: the DFlash2 generation's Session consumers (dflash/generation.zig). |
| *(the runner's accessors)* | | `crates/qwen27/src/decode_round.rs` | The Session's read seam: frame_capacity/offset/capacity/slots/vocab/conv_kernel/set_prompt/state/state4/gdn_layers/committed/kv_heads/cache_layers/cache_ref/logits/capture_taps. |

Gates: Mac 543 / 0, box 457 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-sixth tranche — the qwen27 decode round's Runner)

The Runner over the pool, the attention and the taps, plus the pre-M5 tail rewrite.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/simd_attention.zig` | 123 | `crates/qwen27/src/simd_attention.rs` (macOS-gated) | **`REWRITES`** (the 9 byte-exact (search, replace) pairs over the tail kernel's M5 index lines), **`rewrite`** (the tail slice between `q27_attn_tail` and `q27_attn_merge`, one match per rewrite), **`check`** (the live layout probe kernel compiled and dispatched; each lane pins its S/O element coordinates), and the upstream rewrite test (the port passes it byte-for-byte over attention_mpp.metal). |
| `families/qwen27/decode_round.zig` | 362 | `crates/qwen27/src/decode_round.rs` (macOS-gated) | **The Runner whole**: `init` (the slot/capacity gate, the linear/attention block indices at u32::MAX, the pool over `ng` layers, the pre-M5 check + rewritten or tensor-op attention source, the attention/scratch/bindings/caches over `kv_dim`·capacity, the taps) — **`verify`/`verify_head`/`advance`** → **`verify_impl`** (the ready/position gates, the accepted-chain paths, `round.recurrent` + `attention_plan`, the frame's `set_rows`, the scratch upload, the `current_*` pointers, **the walk over `segments::run_committing` at `COMMIT_EVERY = 4` concurrent**, then taps/offsets or the fingerprint), **`keep`** (the fingerprint gate, the per-layer commit / `upload_keep`+`keep`, the failure check, the offsets from `window.keep(path).length`), **`reset`**, `params`/`metadata`/`attention_plan`/`layer_caches`, and `fingerprint` (sha2 over ids/slots/positions/firsts + per-window start/taps/parents/conv — upstream's std.crypto Sha256). The hooks: `gdn_fn`/`attention_fn`/`tap_fn` (upstream's gdnForward/attentionForward/tap) own the pool/quant/glue/attention walks; the **port's bridge**: `Stages` holds `*mut Model` and the `Mixer` owns boxed closures capturing `*mut Runner` (upstream: fn pointers + `*anyopaque`; the earlier `Box::leak` design leaked per round — the closures now move through the adapter and die with the walk). **Phase 3 (unported)**: `keepDevice`/`completeDeviceKeep` (core/tree_commit_gpu), the ANE drain, the profile seam. |
| `families/qwen27/forward.zig` (rework) | | `crates/qwen27/src/forward.rs` | The Stages' model rides `*mut Model` (upstream's pointer) and the Mixer owns its closures — the walk's state (hidden/residual/pending) unchanged. The Stages' methods return the boxed hook error (upstream's anyerror). The tap propagates errors now (upstream's `try tap(...)`). |

Gates: Mac 543 / 0, box 457 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-fifth tranche — the qwen27 GDN pool, hook and taps)

The per-layer DeltaNet pool over the shared kernels, the linear mixer's hook, and the drafter's tap planes.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/gdn_pool_gpu.zig` | 292 | `crates/qwen27/src/gdn_pool_gpu.rs` (macOS-gated) | **The pool whole**: **`Field`** (13 slabs in upstream's order), **`Metadata`** (the frame's six plan views, all bounds-checked then all copied — `upload`), **`Scalars`** (the conv/a_log/dt/norm spans and their kinds — `from` over the weights' tensors), **`DevicePlan`** (the host plan borrowed + the metadata; the port borrows where upstream's Zig copies), **`Refs`** (z/a/b/output + scalars + the fused zba stride), and **`Pool`**: `init` (Budget + 13 buffers, state/history zeroed, the DeltaNet kernels), `committed`/`committed_span`, `projected`, **`forward`** (validate → upload → prepare → scan), **`forward_chain`** (the accepted-chain checks, the wide-scan choice on 128-dk, prepare/scan/gate/commit_conv + the inline publish dispatch), **`commit`**/`commit_device`/`commit_scan` (the replay in place or to next_state, the conv window, exact bindings 0–8 / 0–6, the (32, dv, nv·keeps) grid), **`commit_publish`** (publish_conv in place, else publish), **`clear_slot`**, and `round` (every buffer span built and bounds-checked, then `gdn::Round::init` over the shared pipelines). `in_place`/`ref_span`/`tensor_span` ride along. The profile spans are Phase 3 (dropped like GLM's; the encodes land on the caller's encoder in the same order). |
| `families/qwen27/gdn_hook.zig` | 46 | `crates/qwen27/src/gdn_hook.rs` | **The linear hook**: `forward` (the qkv projection into the pool's log slab, the zba projection into the frame's mixed buffer, the barrier, then the pool's forward or forward_chain by `accepted_chain`), `commit`, and the helpers `refs` (z/b/a views into the fused zba row, `Scalars::from`) and `device_plan`. Upstream's anyerror → the pool's `Error` (with the new `BadGdnHook`). |
| `families/qwen27/taps.zig` | 65 | `crates/qwen27/src/taps.rs` | **The tap planes whole**: `LAYERS = [5, 19, 33, 47, 61]` (pinned by the upstream test), `Taps.init` (capacity ≤ 128, the capacity·width·2·5 slab), `begin`, `record` (the seen-bit walk, the layer filter, the unstack into the plane), `plane`, `complete`, and `accepted` (the gather over the accepted rows). Tests: the upstream pin + the port's plane-stride/seen-bit walk (live). |

Gates: Mac 540+2 / 0, box 457 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-fourth tranche — the qwen27 quant walk and the decode-round kernels' ground)

The projection quant walk over the lane/row/simd kernels, the ANE launches, and the T103 live-bug fixes.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/simd_qmm.zig` (encode/twinExact) | 92–103 | `crates/core/src/simd_qmm.rs` | **`encode`** (buffers x/W/S/B/args/out at 0–5, `dispatchGroups(groups, threads)`) and **`twin_exact`** (8 probe rows, the tiled result vs the scalar twin's per-row and 2-row results, the commit/wait/failure check, the three u16 slice comparisons). The port's probe stream is its own fixed splitmix64 sequence — upstream feeds Zig's DefaultPrng; the check compares one buffer against another on the same device, so the stream's values are not a pinned contract (documented in place). Live gate: `the_scalar_twin_check_runs` (the answer is chip-dependent). |
| `families/qwen27/quant_gpu.zig` (quant/quantSkip/quantCut/quantImpl, twin, aneInput, mlpAne, addAne) | 68–167, 188–223 | `crates/qwen27/src/quant_gpu.rs` | **The real walk replaces the T103 stub**: **`quant`**/`quant_skip`/`quant_cut` → **`quant_impl`** (the raw 4-bit g64 f32 n%8 path takes the simdgroup tiles via `twin` + `simd_qmm::call/encode`; the other raw path takes the row kernels' `row::call`; the packed path builds the lane `Layout` (bits 4 group 64, sk from `prompt_split` when `prompt`, the skip ranges, the cut groups, f32 output under cuts, reg) and walks rows in REG_ROWS/16 windows with `encode_sums`/`encode`); **`twin`** (the per-[n,k] chip check cached in `twins`); **`ane_input`/`mlp_ane`/`add_ane`** (the Neural Engine's fp16 plane bridges, Phase 3's callers but the launches are quant_gpu's). `Key` gains `skip`/`cut`/`tmr`/`edge` (upstream's struct whole; tmr/edge never set); `Kind` gains `Projection`; `Kernels` gains `row_pipelines`/`simd`/`twins`/`prompt`/`lanes`. The profile spans ride upstream's gpu_profile (Phase 3, dropped like GLM's). **`gpu_weights::Linear.raw` is now `row::Weights` whole** (upstream projection.zig:8), the duplicate `Raw` struct deleted. |
| *(T103 live bugs, caught re-reading the upstream)* | | | **`norm`'s no-residual bindings shifted down one slot** (upstream binds 6 refs when input_norm; the T103 port kept 8-slot indices); **`sum`'s threadgroup width** was `min(64, width/64)` — upstream is `min(width/64, 256)`; **`finish`'s head offsets were dropped** (the launches took `&Buffer`; they now take `glue_gpu::Ref` and bind buffer+offset — the head's last-row offset rides again); **`mixer` skipped the post-hook `enc.barrier()`** (upstream forward.zig:44). |

Gates: Mac 540 / 0 (the twin check runs live), box 457 / 0. Clippy clean (core + qwen27).

## Ported (Phase 2, one-hundred-third tranche — the qwen27 layer program)

The Stages layer walk: the pending residual's program over the frame.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/forward.zig` | 143 | `crates/qwen27/src/forward.rs` (macOS-gated) | **The layer program whole**: **`Stages`** (the model's mutable borrow, the rows, the mixer's hooks, the pending residual, the hidden/residual pair, and the head's rows), **`begin`** (the embedding, the hidden/residual refs taken), **`pre`** (the norm with the pending write — the swap after, and the drafter's tap on the just-mixed rows), **`mixer`** (the hooks' gdn/attention by the layer's kind), **`post`** (the mixer's quant, the post norm, **the pending residual's swap**, the MLP's quant/activation/quant — the ANE share's prompt branch is Phase 3, the GPU path alone), **`finish`** (the final norm, the tap, and the head's quant at all/last/none rows — the last-row offsets riding the hidden stride), and **`encode`** (the serial walk: begin, per layer pre/mixer/post, finish). The hooks' vtable carries boxed errors (upstream's anyerror). `quant_gpu::Kernels` gained its `norm`/`mlp`/`quant` launches and the `Sums` record (upstream quant_gpu.zig:9). |
| *(the port's gate)* | | | **Live: the module compiles with the whole layer walk; the program's live gate rides the decode_round tranche over the real checkpoint. The borrow seam: `encode<'a>` ties the model's and the hooks' lifetimes (the port's `&mut Model` + `Mixer<'a>` mirroring upstream's pointer aliases).** |

Gates: Mac 539 / 0, box 457 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundred-second tranche — the qwen27 model owner)

The Model owner and the qualification walk tying the whole family
together.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/model.zig` | 107 | `crates/qwen27/src/model.rs` (macOS-gated) | **The Model owner whole**: **`supported`** (the qualification walk: the shape's every field — hidden 5120, intermediate 17408, 64 layers, vocab 248320, 24/4 heads, 256 dim, 16/48 gdn heads, dk/dv 128, conv 4, rotary 64 — the layer schedule's every entry, and **the affine formats' every per-module alias resolving to the qualified 4-bit group-64**), **`qualified_generation`** (the GPU generations M1–M5, 13–17, refusing before any weight load), and **`load`** (the config read, the qualification, the checkpoint over the shard files selected to the `language_model.` namespace, the Metal weights over it, the quant kernels, the glue kernels, the frame at `rows`). The Neural Engine's prompt share (ane_mlp.zig) is Phase 3; prompts run on the GPU alone. The upstream generation test. |
| *(the port's gate)* | | | **Live: the module compiles with the whole owner chain; the generation pins ride both machines. The `Formats.quant` field went public (the qualification walk iterates the checkpoint's own aliases).** |

Gates: Mac 539 / 0, box 457 / 0. Clippy clean on qwen27. (One flaky
golden-suite failure on the first workspace run — the Zig-binary
comparison test's server startup; green on the rerun and on the final
count.)

## Ported (Phase 2, one-hundred-first tranche — the qwen27 decode frame)

The 33 buffers a decode round touches, sized from the config.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/gpu_frame.zig` | 58 | `crates/qwen27/src/gpu_frame.rs` (macOS-gated) | **The frame whole**: the 33 fields (ids/dims/positions, the hidden/residual/input streams, the sums, the mixer's mixed/mixer_out/output, the gdn z/a/b, the attention query/key/value and their norms and q_gate, the mlp gate/up/activated/act_sums, the logits and drawn, eps, **the GDN plan's metadata (parents/windows/row_slots/segments/keeps/kept_rows)**, and the rotated key), the **widths from the config** (the sums' padded rows, the mixed span at the widest of gdnQkv/q/2·intermediate/(gdn_v + 2·v_heads), **the two 64·16 spares upstream carries**), **`setRows`** (the ids, positions and dims — the row count and its 16-row pad), and **eps's word** seeded from the config. |
| *(the port's gate)* | | | **Live: the module compiles with the whole 33-buffer set. Live-caught port bug: the upstream widths list carries TWO 64·16 spares — the port's first cut had one, the field count caught it.** |

Gates: Mac 538 / 0, box 457 / 0. Clippy clean on qwen27.

## Ported (Phase 2, one-hundredth tranche — the qwen27 attention kernels)

The M5 target's sparse attention: the scratch, the binding, and the kernel
set.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/attention.zig` | 400 | `crates/qwen27/src/attention.rs` (macOS-gated) | **The attention triple whole.** **`Binding`** (the three descriptor buffers — the meta words, the 8 GPU pointer pairs, the keep map — with `upload` (the plan's metadata + the caches' GPU addresses + the strides, **every cache span aligned on 16 and disjoint from its peers**), `check`/`checkCaches` (the fingerprint plus the pointers and strides matching), `admitDeviceKeep`, `uploadKeep` (the keep map from the plan's two-pass gather rows)), **`Scratch`** (the 15 buffers a round touches — the tile stream, the q rows, the nodes/paths/positions, the qa/qb pack buffers, the po/pa/pl pairs, the keep pairs — sized from the limits, `upload`/`check` by fingerprint), and **`Attention`** (the 16 prefix pipelines by simdgroup count, the 10 io pipelines — pack_a/pack_b/append/tail/merge/gather/scatter/head_norm/rope/gate — and the 2 prompt kernels on tensor-unit chips; **`preprocess`** (the norms and ropes with every output disjoint from every input), **`encode`** (the pack walks, the prompt chunk path over absolute 512-key chunks when the rows are a chain on tensor units, else **the tree path: the prefix chunks by tile stream and the tail by ancestor path, merged**), and **`keep`** (the gather and scatter)). `metal::Encoder::use_resource` joined (upstream's `useResource:usage:`). The two upstream tests (the descriptor sizes' ABI pin and **the fingerprint changing for an ancestor mutation rather than only counts**). |
| *(the port's gate)* | | | **Live: the module compiles with the whole encode chain; the kernels' live gate rides the decode_round tranche over the real checkpoint.** |

Gates: Mac 538 / 0, box 457 / 0. Clippy clean on qwen27.

## Ported (Phase 2, ninety-ninth tranche — the qwen27 glue kernels)

The small operators' launches over the glue ABI.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/glue_gpu.zig` | 108 | `crates/qwen27/src/glue_gpu.rs` (macOS-gated) | **The glue kernels whole**: the five pipelines from the byte-identical `glue.metal` and `copy.metal` (q27_embed, q27_head_norm, q27_slice, q27_add, q27_tap_gather), the **`embedding`** launch (the ABI record checked through the glue's checkEmbed, the ids + the affine triple + the out, (hidden, rows) threads at 256), **`headNorm`** (the Head record, the threadgroups through the ABI's headThreads), **`unstack`** (the Slice record's bounds, (width, rows) threads), **`residual`** (the Add record, unfenced), and **`tapRows`** (the Gather record: rows ≤ capacity, exactly 5 planes, **every buffer's bounds checked against the capacity·width·planes arithmetic** — the gather never reinterprets activations). The slice/add/gather records ride the C layout. |

Gates: Mac 536 / 0, box 457 / 0. Clippy clean on qwen27.

## Ported (Phase 2, ninety-eighth tranche — the qwen27 glue ABI)

The native operator records and the dispatch geometry, host-only.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/glue.zig` | 63 | `crates/qwen27/src/glue.rs` | **The glue ABI whole**: the float types the kernels unpack, the six C-layout records (**`Norm`/`Head`/`Embed`/`Rope` at 24 bytes, `Element` at 16, `Post` at 32** — the eps word's offset pinned at 20), **`normThreads`** (the width on 512 with 16384 the ceiling, the residual flag, the finite eps; the reduction geometry identical at one and many rows — 320 groups at 5120), **`headThreads`** (the width on 32, the stride ≥ width, 1024 at most over the 32-stepped ceil), and **`checkEmbed`** (the affine spec checked, the width on the group, the width·bits on 32). The three upstream tests. |

Gates: Mac 536 / 0, box 457 / 0. Clippy clean on qwen27.

## Ported (Phase 2, ninety-seventh tranche — the GDN round's encodes)

The borrowed-buffer round: the span checks, the buffer set, and the
dispatch encodes over the DeltaNet pipelines.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/gdn.zig` | 180 | `crates/qwen27/src/gdn.rs` (macOS-gated) | **The round whole**: **`Span`** (the bounds/alignment check through the contract's `checkSpan`, the bind, and the overlap test by buffer identity), **`Buffers`** (the 27 spans a round touches) with **`check`** (every span against the dispatch's byte counts, the four-byte alignments on the f32-carrying spans and the metadata, and the **read/write aliasing rules** — no write overlaps a read or an earlier write), and **`Round`** (the shape gates: the plan's rows matching the params', the keeps matching the segments', every pipeline's SIMD shape — 32 wide, the tree/replay at 128 threads; the encodes: `prepare`'s two binds and the (2·nk+nv, rows) grid, `forward`'s tree + post with the state grid, **`scanChain`** (the wide prompt grid at dv/4 columns a simdgroup when dk = 128), `gate`, `commitConv`, `commit`'s replay + conv, `stateGrid`'s (32, dv, nv·segments) threads at (32, 4)). The dispatch encodes ride the DeltaNet tranche's pipelines. |
| *(the port's gate)* | | | **Live: the module compiles with the whole encode chain; the span checks' live gate rides the pool tranche (the buffers come from real dispatches).** |

Gates: Mac 533 / 0, box 454 / 0. Clippy clean on qwen27.

## Ported (Phase 2, ninety-sixth tranche — the Qwen3.8 Metal weights)

The Metal graph over the checkpoint_metal reader: the NT32 packing walks
and the per-layer lanes.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/gpu_weights.zig` | 135 | `crates/qwen27/src/gpu_weights.rs` (macOS-gated) | **The Metal graph whole**: `Gdn`/`Attention`/`Layer`/`Weights` (the affine layouts own their packed buffers, the scalars borrow the checkpoint's), **`quant`** (the exact metadata: u32 words at [n, k/8], bf16 scales/biases at [n, k/64]), **`prepare`** (the tensor-unit NT32 pack: the member K split kept across the stack, the m5Split override, **the packing walk's tile-major layout through the projection's index** — words 8 at a time, the (scale, bias) pairs group-major), **`prepare_rows`** (the no-tensor-unit path: the checkpoint's own row-major bytes copied whole, the row weights validated), **`load`** (the namespace gate — flat or `language_model.`, both present ambiguous — the layers by kind with the zba/kv stacks packed as one walk of three/two members, the conv/A_log/dt_bias/norms at the native shapes, the gu pair and the down, the embed/norm/head), and **`laneOrder`** (tensor-unit projections leave load in lane_projection.reg_layout — the order quant_gpu's reg kernel reads — through the port's `lane::reg_order`). `Buffer::inner` is public (the reg order's jobs read the raw id), `lane_projection` re-exports the canonical `Ref`. |
| *(the port's gate)* | | | **Live: the module compiles with the whole graph's walks; the packing walk's byte layout is pinned by projection.rs's packed_index tests. The Metal graph's live gate rides the qualify path over the real checkpoint.** |

Gates: Mac 533 / 0, box 454 / 0. Clippy clean on qwen27 and core.

## Ported (Phase 2, ninety-fifth tranche — the simdgroup qmm)

The row-exact 4-bit projections before the M5: the simdgroup-matrix tiles
and the scalar twin.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/simd_qmm.zig` | 158 | `crates/core/src/simd_qmm.rs` (macOS-gated) | **The simd qmm whole**: **`splits`** (the K chunks by output width alone — 32/16/8 at 64/6144/34816 — so a row's reduction tree never depends on the window's row count), **`tiles`** (the simdgroup output tiles within the 16 KB reduction buffer, halving until they fit), **`scalarBlock`** (the groups the scalar twin stages at 1-2 rows within 20 KB, 0 outside), the **`Args`** record (the C layout), **`Pipelines`** (the mma tiles by [s][nt][rt] — only the 12 shapes whose reduction buffers fit compile — and the scalar twin by [s][nr][rs]), **`call`** (the gates: n on 8, k on 64, both inside i32, the rows inside i32; the scalar twin's nr/sgs/per arithmetic with the threadgroup floor; the mma path's rt = ceil(rows/8) capped at 2, the nt tiles, the simdgroup count min(s, 16, maxThreads/32); the grids), **`Matrix`** (the checkpoint's [n, k] at byte offsets), and **`encode`** (the six buffers + args at 0-5). The two upstream tests plus the live compile-and-call. |

Gates: Mac 533 / 0, box 454 / 0. Clippy clean on core.

## Ported (Phase 2, ninety-fourth tranche — the row projection)

The no-tensor-unit path's kernels, weights and dispatch calls.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/row_projection.zig` | 131 | `crates/core/src/row_projection.rs` (macOS-gated) | **The row path whole**: `Weights` (row-layout words/scales/biases at byte offsets, the shape windows — n on 8-row boundaries, k on 16 and group, the group in [16, 512] on 16 with 512 divisible, the 2/4/6/8-bit codes), `Experts` (matrices back to back, the slots sharing one x row per repeat ≤ 16), **`Pipelines`** (the 32 pipelines: plain/relu2 × indexed/indexed_relu2 by code width and sum mode, compiled from the byte-identical `kernels/metal/core/row_projection.metal`), and the **dispatch calls** (`call`'s dims [k, n, group, rows, 1, 1] and the n/(4·2) groups; `call_indexed`'s [k, n, group, slots, experts, repeat] with the whole top-k slot groups). The three upstream tests (the indexed call's whole-group rule, the served shapes' pins, the refusals) plus the live compile. |

Gates: Mac 530 / 0, box 454 / 0. Clippy clean on core.

## Ported (Phase 2, ninety-third tranche — the Metal checkpoint reader)

The shared safetensors index read into Metal buffers, the qwen27 GPU
weights' own reader.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/checkpoint_metal.zig` | 220 | `crates/core/src/checkpoint_metal.rs` (macOS-gated) | **The Metal checkpoint whole**: `Tensor` (a view into its shard's buffer, the `host` typed reads over shared storage), `Checkpoint::addFile`/`addFileSelected` (the selected namespace's contiguous region — begin the tensors' minimum start, limit their maximum end — read on **8 threads over the destination's chunks**, the copy the load's main cost), `index`/`get`/`has`/`own`/`set`/`residentBytes`, and the upstream test whole (the full and selected views' resident bytes 30/26, the relative offsets 4/0, the borrowed bytes equal through both views, the padding absent from the selected view, the duplicate re-add refusing, the absent namespace adding nothing). |
| *(the port's gate)* | | | **Live on the Mac: the upstream test. Live-caught port bugs: the parse reads the WHOLE file image (the 8-byte length prefix, header, data) — the port's first cut fed the header without the prefix and the parse refused; and the selected region's min/max walked with the init values backwards (limit starting at usize::MAX then max'd never came down — the selected view pushed no shard and read as empty). The 8-thread pread rides Rust's scoped threads over the buffer's disjoint chunks.** |

Gates: Mac 527 / 0, box 454 / 0. Clippy clean on core.

## Ported (Phase 2, ninety-second tranche — the DeltaNet kernel set)

The model-independent DeltaNet pipelines the qwen27 GDN rounds ride.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/deltanet_kernels.zig` | 34 | `crates/core/src/deltanet_kernels.rs` (macOS-gated) | **The DeltaNet set whole**: the ten pipelines (`pre`, `tree`, `replay`, `post`, `conv_commit` in the round's `Pipelines`; `publish`, `clear`, `chain`, `publish_conv`, `chain_wide` beside them) compiled once from the byte-identical `kernels/metal/core/deltanet.metal`, with **the chain's SIMD shape gating the whole set** (32 wide, 128 threads at least — the round walks' own precondition). The kernels' kernel sources were already byte-identical in the port's tree; this tranche wired the compile. |
| *(the port's gate)* | | | **Live on the Mac: the ten pipelines compile, the chain's SIMD shape holds (32 wide, ≥ 128 threads), and all ten live.** |

Gates: Mac 526 / 0, box 454 / 0. Clippy clean on core.

## Ported (Phase 2, ninety-first tranche — the Qwen3.8 runtime sources and the quant kernels' specialization)

The runtime-compiled kernel set's templates and the specialization the
pipelines cut them at.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `kernels/metal/qwen27/*.metal` (the 12 texts) | | `kernels/metal/qwen27/` (already byte-identical) + `crates/qwen27/src/runtime_sources.rs` | **The runtime sources embedded**: xsum, norm_xs, norm_input, mlp_xs, mlp_ane — each carrying exactly one **Q27_SPECIALIZE** mark the specialization cuts at — plus the attention/glue/prompt texts the later tranches embed. The embed test pins the one-mark rule. |
| `families/qwen27/quant_gpu.zig` (the specialization half) | 233 | `crates/qwen27/src/quant_gpu.rs` (macOS-gated) | **The specialization and the padded rows**: `specialize` (the template's definitions land at the mark: the xsum's `K, GS=64`, the norms' `K`, the mlp's `N`, the ANE bridges' `H, N, A`), `kernel_name` (upstream's mangled forms), `Key`/`Kind`, and **`padded`** (16-row tiles; **live-caught: the port's first translation multiplied before dividing — 16·(rows+15)/16 with rows=16 gives 31, upstream's own form pads to the next 16-row tile**), and `Kernels::get` (the cache's once-per-key compile). The launch walks (quant/sum/norm/mlp/ANE bridges) ride the Metal tranches' encoder seam. |
| *(the port's gates)* | | | **Live on both machines: 4 tests (the specializations' definitions, the padding, the mangled names, the one-mark rule over all five templates). The GPU launch paths get their live gate with the encode tranches.** |

Gates: Mac 525 / 0, box 454 / 0. Clippy clean on qwen27.

## Ported (Phase 2, ninetieth tranche — the Qwen3.8 projection splits)

The lane projection's K-split tables and the NT32 packing's destination
layout — the GPU prepare's arithmetic pinned host-side.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/projection.zig` (the host half) | 112 | `crates/qwen27/src/projection.rs` | **The split tables whole**: **`split`** (the doubling walk: the tiles under 1024 and the K slices keeping 8+ groups each — the stacked gate-up keeping its member split rather than recomputing it from the stacked width), **`m5Split`** (the M5 reg kernel's table: 10240/5120→2, 6240/5120→2, 5120/6144→4, 2048/5120→4, 5120/17408→4), **`promptSplit`** (the prompt rows' own table: 34816/5120→1, 10240/5120→1, 5120/17408→2, 5120/6144→2, 12288/5120→2), and **the NT32 packing walk's destination index** (the tile-major group layout the lane kernels read: `((base + r) / tile) * (k/64) + g) * tile * 8 + ((base + r) % tile) * 8`). The `prepare` walk's GPU halves (the tensor-unit pack and the no-tensor-unit rows path) ride the Metal tranches. The upstream test plus the tables' and index's own pins. |
| *(the port's gate)* | | | **Live on both machines: 3 tests. The split pins ride upstream's own five widths (the stacked gate-up at 17408 rows splitting 2, the 34816-row stacked prompt splitting 1); the packing index's four corners pin the tile-major layout the GPU tranche's copies must produce.** |

Gates: Mac 521 / 0, box 453 / 0. Clippy clean on qwen27.

## Ported (Phase 2, eighty-ninth tranche — the DFlash2 toy fixtures)

The toy drafter graph over a real shard: the native metadata's refusals
without a model or GPU.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/dflash/fixtures.zig` | 81 | `crates/qwen27/src/dflash/fixtures.rs` | **The toy fixtures whole**: the toy config (hidden 64, intermediate 128, vocab 64, 8 heads / 4 kv / 8 dim, mask 63, window 16, rank 16, topk 2 — the derived widths riding), **the tensor shapes by name** (the fc at hidden×5·hidden, the selector's hidden_projection and the two codebooks at vocab×rank, the base kernels [2, 2, hidden], the kernel projections at dynamic×hidden, the attention/mlp projections at their widths, the norms at head_dim), the **store as a real safetensors shard** (the fake source became a file — the same choice the qwen27 weights tests made; the target's embed/head as dense BF16 beside the 81 native tensors), and **the graph's load over it** (81 native tensors preserved, the embed/head bindings riding the shard's own tensors). The broken-metadata cases: **an F16 native tensor refused** (a cast cannot fix the dtype) and **a wrong shape refused** — the shard's header declares the wrong shape and its data span follows it, so the file stays parseable and **the loader's own shape check refuses** (upstream's fake source served the wrong shape directly; the port's honest equivalent moves the lie into the header). The two upstream tests. |
| *(the port's gate)* | | | **Live on both machines: 2 tests. The live-caught test-infrastructure items: the broken header's data span must follow the declared (wrong) shape for the shard to parse (the offsets' consistency is the file format's own rule), and the closure-captured store in the first test's draft leaked into the second (a helper function per case, the store's seq-numbered dirs keeping the tests parallel).** |

Gates: Mac 519 / 0, box 450 / 0. Clippy clean on qwen27.

## Ported (Phase 2, eighty-eighth tranche — the DFlash2 selector)

The parent-conditioned tree search and the operator contracts it rides.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/dflash/selector.zig` | 123 | `crates/qwen27/src/dflash/selector.rs` | **The tree search whole**: `Tree::verify_parents` (the roots shift to the pending row while the descendants retain their topology — each parent +1, a parent past its own row refused), **`native`** (a codebook row's bf16 value through the `bits << 16` read, the bounds and finiteness checked), **`edges`** (the strict-float rank-order sum of predecessor · projected · successor), **`expand`** (the candidates' scores: the unary and the codebook edge over the temperature, the noise draw when present, the tau scale; the softmax's max-shift and log normalizer; the pick order the score first, ties by the candidate order; the children's frontier nodes carrying the cumulative score), and **`propose`** (the gates: the config's check, the codebooks' BF16 shape, the lattice's shape/ids/finiteness, the anchor inside the vocab, the nodes ≤ 32, the children ≤ 4, the topk ≤ 16, the options finite and positive; the best-first walk while the frontier holds and the nodes remain, each popped node recorded and expanded while its depth leaves lattice rows), and **`Tree`**. Plus the operator contracts the search rides: **`Preparation`** (the qualification's parity/hashes per mode), **`View`** (the handle/rows/width/stride/dtype without silent casts), and **`Lattice::check`** (the shape, the ids inside the vocab, the finiteness, the per-row candidates distinct). The upstream tests. |
| *(the port's gate)* | | | **Live on both machines: 5 tests. Two live-caught port bugs, both the same shape as T84's: the parents' check treated −1 as a huge unsigned index again (the tree roots refused — the non-negative rule applies only when the parent is), and the test's own projected slice didn't follow its depth change. The strict-float sum order rides the scalar `f64` path; the GPU tree follows with the runtime tranches.** |

Gates: Mac 516 / 0, box 448 / 0. Clippy clean on qwen27.

## Ported (Phase 2, eighty-seventh tranche — the DFlash2 weights graph)

The drafter's native BF16 graph, its inventory, and the adapter protocol's
host contracts.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/dflash/weights.zig` | 125 | `crates/qwen27/src/dflash/weights.rs` | **The drafter's graph whole**: `Attention`/`Conv`/`Mlp`/`Layer`, **`Graph`** (the five layers, the fusion fc, the hidden_norm/norm, the selector's hidden_projection and the two **unsuffixed BF16 codebooks**, the target's embed and head as separate owners), **`names`** (the exact 81: 6 globals + 15 suffixes a layer), **`inventory`** (the names covering the config's own list, duplicates refused), `get` (BF16-only native tensors at the exact shape — a wrong dtype or a cast refused), **`target`** (the target binding: a dense f16/bf16/f32 matrix at vocab×hidden, or the quantized trio re-validated), and `load` (the graph whole over the checkpoint's mmaps, the 'static keep-open lifetime). The inventory test. |
| `families/qwen27/dflash/operators.zig` (the host half) | 91 | `crates/qwen27/src/dflash/` (the Ops vtable follows with the runtime tranches; the Preparation/View contracts land with the execution tranche) | The adapter protocol's shapes and preparation claims — the vtable's Rust shape is the runtime trait; the host contracts (Preparation's qualification, View's shape/dtype/stride) are checked at the execution tranche. |
| *(the port's gate)* | | | **Live on both machines: 1 test + the graph's compile. The inventory's exactness (81 names, duplicates refused) is the load path's admission; the fixtures' toy graph rides the execution tranche's runtime.** |

Gates: Mac 512 / 0, box 444 / 0. Clippy clean on qwen27.

## Ported (Phase 2, eighty-sixth tranche — the session's selection contracts and the DFlash2 config)

The greedy stream's host contracts and the drafter's config — the qwen27
family's remaining host-only pieces.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/session.zig` (the host half) | 125 | `crates/qwen27/src/session.rs` | **The selection contracts**: **`argmax`** (BF16 bits read as `bits << 16` — the Python row backend's own values; a nonfinite score refused; **ties choose the lowest token ID** because the walk only replaces on a strictly greater score), and **`topTwo`** (the first two logits with first-ID ties retained, nonfinite refused). The Runner's session methods (prefill/promptChunk/decodeChunk/step/greedy/fingerprint) ride the decode-round tranches with their GPU frame. The two upstream tests. |
| `families/qwen27/dflash/config.zig` | 164 | `crates/qwen27/src/dflash/config.rs` | **The DFlash2 drafter's config whole**: the stock shape (5120/17408/5 layers/32 heads/8 kv/128 dim, the 64 target layers, block 8, mask 248070, window 2048, group 16, conv 2, rank 256, topk 16), the **derived widths** (q/kv, the 5-tap width, the dynamic width, the depth 7), **the counts** (81 tensors, 47 eligible linears), `check` (the dims nonzero, the divisibility, the block/conv/layer windows, the mask and topk inside the vocab, the window ≥ block, the eps/theta finite, **the taps exactly the stock five after the decoder blocks** — 5/19/33/47/61, unique, each inside the target layers, the q width on 64), `require_stock` (every field the stock build pins), and **`parse`** (the nested `dflash_config`, the DFlash2DraftModel architecture, the non-causal sliding schema — is_causal/attention_bias/tie_word_embeddings all false, use_sliding_window true, dropout 0, the default rope type, the sliding_attention layer types, the five taps). The five upstream tests (the stock counts, the taps unshiftable, the block/finite refusals, the nested fixture resolving exactly the stock default, a causal reading refused). |
| *(the port's gates)* | | | **Live on both machines: 8 tests. The selection pins ride the BF16 bit pattern exactly (0xc000's negative, 0x3f80's ties, 0x7fc0's NaN); the drafter's schema refusal rides the causal flip. The session's Runner half and the drafter's execution land with the GPU tranches.** |

Gates: Mac 511 / 0, box 443 / 0. Clippy clean on qwen27.

## Ported (Phase 2, eighty-fifth tranche — the Qwen3.8 round plan)

The decode round's host plan: the feeds and draws over the stream windows.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/round_plan.zig` | 107 | `crates/qwen27/src/round_plan.rs` | **The round plan whole**: `Round::init` (1..=64 streams of 1..=128 rows, the slots unique, the token ids inside the vocabulary, the rows inside the capacity, the parent chains defaulting to the linear chain — row r's parent r−1, the first's −1 — and the windows built from them; the ids flattened, **the feed positions the streams' own histories** (sibling lanes sharing a depth share the position) and **the draw positions the successor** (+1, u64 so the last row's draw is representable)), and **`recurrent`** (the GDN plan over the round's windows with each stream keeping in its own slot — the paths' kept rows riding the plan's own flatten). The two upstream tests plus the port's token-id pin. |
| *(the port's gate)* | | | **Live on both machines: 3 tests. The feed/draw split's pin rides the tree parents (17, 18, 18, 19, 19 vs 18, 19, 19, 20, 20) and the recurrent plan's kept rows through the shared-slot rounds.** |

Gates: Mac 504 / 0, box 436 / 0. Clippy clean on qwen27.

## Ported (Phase 2, eighty-fourth tranche — the Qwen3.8 attention plan)

The sparse attention's host plan: the metadata words, the tile/row maps,
the ancestor paths, and the keep's gather rows.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/attention_plan.zig` | 216 | `crates/qwen27/src/attention_plan.rs` | **The attention plan whole**: the geometry (the 27B target's 24/4/256/64 pinned, the 6-head group), **`Plan::init`** — per stream the depth walk (a parent −1 or a local index before the row; the first row's −1), the prefix-tile boundary (pt = start/tile·tile when shared, else 0), the chunk counts (ca over pt, cb over the window's deepest position), the per-stream metadata words (the 12 words: pt, ca, rows, tile first, start, cb, row first, the capacity·dim twice), the global words (streams, ca_max, tiles, cb_max, rows, tiles·16, ca_max), the tile→stream map, the query-row map (each tile's 16 rows in the stream's group order, the padding rows 0), the (depth, stream) nodes, **the ancestor paths** (PATH_WIDTH words a row, each row's path copied from its parent's and its own row appended), and the positions — then **`physical`** (a logical key's physical row: shared keys before the start pass through, keys past the row's position invisible, the row's own ancestors through its path), **`workspaceBytes`** (the prefix and tail attention scratch plus the keys' staging, checked), and **`keepRows`** (the two-pass gather: each kept row's (stream, source, destination, row), the path validated as the plan's own prefix chain — clobbering a later source is impossible by construction). The five upstream tests. |
| *(the port's gate)* | | | **Live on both machines: 5 tests. Two live-caught port bugs: the parents' check treated a −1 parent as a huge unsigned index (the first row of every window refused — the check must apply the local-index rule only when the parent is non-negative), and the chunk count ca used `div_ceil` where upstream's integer division `(pt + chunk − 1) / chunk` counts the chunks *crossing* pt (the pinned metadata words 9 and 13 caught both).** |

Gates: Mac 501 / 0, box 433 / 0. Clippy clean on qwen27.

## Ported (Phase 2, eighty-third tranche — the Qwen3.8 GDN contracts)

The DeltaNet window's host contracts: the stream tree, the dispatch records,
the flattened plan, and the pool's budgets — no GPU anywhere.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/state.zig` | 117 | `crates/qwen27/src/state.rs` | **The stream window whole**: `Window::init` (the tree from the parents: depths by ancestor, the conv lookups taps-wide per row — local indices before the window's start, absolute after; the first parent −1, a parent past the row refused, the depth past the capacity refused as ContextFull), `position` (start + depth), and **`keep`** (the accepted path must be a prefix chain: each row the previous's child; the commit names the new history length, the exact replay rows, and the final conv row). The three upstream tests. |
| `families/qwen27/gdn_contract.zig` | 113 | `crates/qwen27/src/gdn_contract.rs` | **The dispatch contracts whole**: `Storage` (bf16/f32, an f16 cast refused), `WeightKinds` (the four flags packing one u32), the C-layout **`Params`**/`Segment`/`Keep` records (40/16/16 bytes), **`Shape`** (the head-group and dk/conv-kernel windows: k_heads and v_heads ≤ 128 and complete, dk == dv in [32, 256] on 32, conv_kernel in [2, 8]; the qkv/value/state/conv widths), `params` (rows ≤ 128, slots ≤ 64, the eps finite), **`Bytes`** (the dispatch's thirteen byte counts, the zba_stride's minimum, the params record compared byte-identical to the shape's own), `count_bytes`' checked product, and **`check_span`** (2- or 4-byte alignment, in-bounds, the required minimum). The five upstream tests. |
| `families/qwen27/gdn_plan.zig` + `gdn_pool.zig` | 69 + 106 | `crates/qwen27/src/gdn_plan.rs` | **The flattened plan whole**: `Plan::init` (the per-stream inputs flatten into parents, conv windows (local before the segment's first, absolute after), row slots, the Segments and Keeps, and the kept rows' global indices; the rows summing to the params', the destination slots unique, the accepted paths validated), **`validate_plan`** (the pool's own check: the segment layout contiguous, the slots' uniqueness, every conv window re-derived from the parents, the kept rows the exact prefix chain, the totals landing) — and the **`Budget`** (the per-layer slots'/rows' byte counts, the snapshot slab one round's worth regardless of layers or slots, the log's five buffers, the scratch's sum, the state/history offsets' bounds). The six upstream tests (unequal windows' flatten, the empty keep and duplicate destinations, the bad paths, the budget pins, the larger-slot-pool plan refusing a smaller bank, the cross-stream conv rows and broken retained paths). |
| *(the port's gates)* | | | **Live on both machines: 14 tests over the three modules. The upstream tests were already exhaustive — the port's live-caught items were its own: the usize/u32 arithmetic in the kept-row chain check and the test module's Config import. The plan's records carry the C layout (`#[repr(C)]`), the GPU tranches' setBytes shape.** |

Gates: Mac 496 / 0, box 428 / 0. Clippy clean on qwen27.

## Ported (Phase 2, eighty-second tranche — the Qwen3.8 weights graph)

The complete target graph over the checkpoint's native tensors, and its
builder's failure shape.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/weights.zig` | 163 | `crates/qwen27/src/weights.rs` | **The weights graph whole**: `Mlp`/`Gdn`/`Attention`/`Mixer`/`Layer`, and **`Weights`** (embed, norm, head, the scheduled layers) with **`tensorBytes`**' checked sum; **`namespace`** (the flat or `language_model.` spelling, both present ambiguous); the **builder's per-module reads** — the linears through the checkpoint's validate, the tensors floating-only at the exact shape, and **the conv's three accepted spellings** ([C, K], [C, K, 1], [C, 1, K]); the layer walk by the config's kind (the gdn's qkv/z/b/a/out + conv + A_log/dt_bias/norm at the value dims, the attention's q/k/v/o + q/k norms at the head dims), the mlp's gate/up/down at the intermediate, and the embed/norm/head. The tensors borrow the checkpoint's mmaps — the 'static lifetime names the caller's keep-open contract where upstream frees records in deinit. |
| `families/qwen27/weights_test.zig` | 171 | `crates/qwen27/tests/weights.rs` | **The builder's tests whole** (the fake source became a real safetensors shard on disk, so the borrowed-byte pins read through the port's mmap path): the full graph covering the scheduled layers with the byte sum exact, the nested namespace with the per-module dense override, the truncated query refusing, the conv's singleton placement and the wrong kernel width refusing, the norm's width/dtype contract, a missing late-layer tensor refusing, **two namespaces ambiguous**, and **a wrong schedule refusing to reuse an attention matrix as recurrent weights**. |
| *(the port's gates)* | | | **Live on both machines: 8 tests. Live-caught test-infrastructure bugs on the way: the shard writer's offset arithmetic (a header entry built twice collided), the temp dirs colliding between tests (a per-test sequence number), and the borrowed tensors' keep-open contract (a dropped checkpoint SIGBUSes the mmap reads — the tests now leak it exactly as the engine will own it).** |

Gates: Mac 482 / 0, box 414 / 0. Clippy clean on qwen27.

## Ported (Phase 2, eighty-first tranche — the Qwen3.8 dense foundation)

The qwen27 family (Qwen3.8-27B + DFlash2) begins: the text config, the
affine formats, and the checkpoint contracts — host-only, riding both
machines.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/config.zig` | 304 | `crates/qwen27/src/config.rs` (the new crate) | **The dense text config whole**: the shape (q/kv/gdnQkv dims), the layer schedule (explicit layer_types or the full-attention interval, the kind per layer), the rotary metadata (partial factor, theta precision, mrope section), and the **ordered EOS ids merged from config.json and generation_config.json in first-seen order** (nested arrays flattened, past-vocabulary refused, 8 max, none missing refused), plus the refusals: not a dense qwen3_5 (MoE, tied embedding heads), unsupported gates/activations/state dtype/mrope, malformed scalars without cast traps, incomplete head groups, and the shape products' overflow. The ten upstream tests ride upstream's own fixture and edits. |
| `families/qwen27/affine.zig` | 150 | `crates/qwen27/src/affine.rs` | **The affine formats whole**: `Spec` (2/3/4/5/6/8 bits × 32/64/128 groups), `canonical` (the module path with the weight suffix and every known prefix stripped iteratively), the block search (root's quantization before text_config's quantization_config), the global spec, and **`resolve`** (the most specific canonical alias wins, boolean aliases take or drop the global, dictionary overrides parse with a 4-bit fallback, conflicting aliases refuse, no alias falls back to the global, an unsupported quant_method refuses the file). Six upstream tests. |
| `families/qwen27/checkpoint.zig` | 180 | `crates/qwen27/src/checkpoint.rs` | **The projection contracts whole**: `validate` (dense native f16/bf16/f32 at the exact shape and bytes; the quantized trio's u32/i32 words, floating scales/biases, k on group and word boundaries, the byte counts exact), `linear` (the weight plus optional scales/biases over the formats' resolution — a dense override reads without converting), and `shape` (the byte count's checked product). Seven upstream tests (the borrowed-bytes pins ride the port's mmap-backed shards; the fake-Source test became a real checkpoint file). |
| *(the port's gates)* | | | **Live on both machines: 22 tests. A live-caught port bug: `canonical` stripped only the first matching prefix** — the pinned alias test (`model.language_model.model.layers.3…` → `layers.3…`) needs the iterative strip; the port now strips each prefix once in order, exactly upstream's loop. The Linear lifetime follows the checkpoint's borrow (upstream's vtable erased it; the port names it). |

Gates: Mac 474 / 0, box 406 / 0. Clippy clean on qwen27.

## Ported (Phase 2, eightieth tranche — the speed-up settings)

The settings file's shape and validations, and the pair minimum — testable
with no fabric.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/tp_settings.zig` | 144 | `crates/flashnext/src/tp_settings.rs` | **The settings parse whole**: the JSON-values read (a typed parse links compiler-rt's quad floats upstream), the **links** (each a peer rank, the device string, the meeting via, the ports, the name, the GID), the **plus-joined arrays describing one physical peer** (`devices`/`vias` joining with `+`, the old singular form retained, both present refused, empties, embedded plus or NUL refused), **deviceParts's BadDeviceList rules** (a part empty, ≥ 64 bytes, with a control character, duplicated, or past 8 members refuses — this drove the link's member count, so a duplicated device refuses the whole file), the **via count matching the members** (one via serves all, N vias serve one each), the **port lists** (exactly N members, nonzero, unique; the head port plus N members must fit u16), the **GID default** (−1 automatic per-member for >2 members, else 1) and its floor, and **`pair_min`** (FZ_PAIR_MIN: positive and a u32, else the default — 0 would split the 96-token warm-up). The `Link` carries the settings half; the verbs layer that opens it is Phase 3 with the fabric. Upstream's four tests ported whole. |
| *(the port's gate)* | | | **Live: all four tests. A live-caught port gap: the first validation case (a duplicated device) passed the parse until deviceParts's duplicate refusal was ported** — the plus-join alone was not enough; upstream's BadDeviceList rules are what make the file's shape strict. |

Gates: Mac 452 / 0, box 384 / 0. Clippy clean on flashnext.

## Ported (Phase 2, seventy-ninth tranche — the FlashNext pack-source contracts)

The reader's identity rules and the cache's readiness, against the built
packs.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/pack_source_test.zig` | 167 | `crates/flashnext/tests/pack_source.rs` | **The pack-source contracts whole** (the fixture generator rides a local copy of tests/pack.rs's builder): the reader **accepts a matching pack** both through the fs path and the mapped bytes, **refuses a checkpoint changed after the build** (a one-byte grow moves the size and header hash), **takes an unmarked pack with a warning and refuses a mismatching recorded source** (every dump the Python tool makes has no `__metadata__`), the **io and mapped identity paths producing the same text** (starting `index `), the **identity text order-free** over the shard list, and the **pack cache's readiness** (empty not ready, a real build ready, an interruption between the two writes not ready, an empty pack_mlx as bad as a missing one, a changed checkpoint not ready). |
| *(the port's gates)* | | | **Live: all six tests. Two live-caught port bugs, both real refusal-path bugs**: **the port's check refused packs with no recorded source** where upstream warns and accepts (the check now parses the header's `__metadata__` tf_source and compares it to the identity text — upstream's `recordedSource`/`PackHasNoSource` shape — instead of a JSON prefix match, which also fixes the comparison to the exact source string), and **packs_ready read only the first 4096 bytes** — a header longer than that failed the check's own 8+hl bound and read as not-ready; the check now sees the whole header text. Both caught by upstream's own unmarked-pack and readiness tests. |

Gates: Mac 448 / 0, box 380 / 0. Clippy clean on flashnext.

## Ported (Phase 2, seventy-eighth tranche — the FlashNext pack tests)

The weight-pack builder against a synthetic checkpoint, each transform
checked against a hand-computed value.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/pack_test.zig` | 525 | `crates/flashnext/tests/pack.rs` | **The pack builder's own tests whole**: the fixture generator (`writeCheckpoint` — 2 layers (gdn then attention) with their hc pairs and gates, the gdn block's projections/conv/A_log/dt_bias/norm, the attention block's projections/norms/indexer norms, the PLE pair and its 16 n-gram shards of growing rows, the mixer, the vision tower's rank-five entry, lm_head, the whole MTP layer — every quantized K 32 so the stacks land on the lane width), **the centered scale's two branches** (around one: 1.25, 0.5 and 1.0 unchanged through the f32 round trip; around zero: 1 + w directly), **the norm storage detection** (mean 1.0 → around one; 0.25 → around zero; 0.5 → ambiguous refused; fewer than 8 anchors → false without reading), **the full build byte for byte** (63 decode + 15 mlx + 9 mtp mlx tensors; eps 1e-6; the hc scales at 1 + 1.25; the down stack's concat with the inject's own scale base; the gdn in-stack's identity tiling with qkv/z/b/a in order; alog 2.0→0x4000 and 9.0→0x4110 rounded from f32; the attention stack's three tiles; **the router's shared-gate dequantization across word boundaries** (code 1 = 3.0, code 5 = 63.0 across words 0 and 1, code 12 = 3.0 in word 2); the head's four tiles; the ple starts [0, 3, 10, 21, 36, 55, 78, 105]; the mixer's no block_inject; the mlx pack's checkpoint-layout words; the mtp mlx pack), and **the draft vocabulary** (64 ids: pads 0 and 1 first, then 10..71; the gathered head rows at the sorted ids; 63 + 39 = 102 decode tensors). |
| *(the port's gates)* | | | **Live: all four tests. Three live-caught port-side issues**: the fixture writer's Zig-to-Rust brace escape (`}}` in Zig prints ONE brace; the port's `}}}}` closed the header early and the safetensors parse refused — the pinned byte values caught it), and **gatherDraftHead's word reads now go through from_le_bytes** — the shard's tensor offsets need not land 4-byte aligned once a 2-byte vision entry precedes the head (the aligned cast tripped Rust's own precondition; upstream's byte-slice semantics tolerated it). The trace instrumentation used to find the first came back out. |

Gates: Mac 442 / 0, box 374 / 0. Clippy clean on flashnext.

## Ported (Phase 2, seventy-seventh tranche — the FlashNext host contracts)

The metadata contracts upstream runs on a CPU with no Metal anywhere —
these ride both machines.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/host_test.zig` | 325 | `crates/flashnext/tests/host.rs` + `config.rs  read_bytes` | **The host contracts whole** (the index admission's seven cases already live in load_admission.rs; the six-bit round trip and the affine shapes already pinned in affine.rs — this tranche adds what was missing): the **pinned public config's SHA-256 and every declaration** (hidden 2560, wide 10240, 36 linear layers of 48, convWidth, indexer_kv_heads, the MTP layer's kind/hybrid/no-source-layer, the eos pair [248046, 248044], mrope_section [11, 11, 10] interleaved, the 6-bit group-32 affine), the **metadata-changes refused** (17 layers, 3 indexer kv heads, an unsupported rope type), the **index spelling** following its shard names both ways, the **toy config's derived dimensions** (wide 256, convWidth 128, 4 n-gram heads, 1 PLE layer, kind(2) refused, rotary 8, the eos), the **module quantization's override semantics** (raw: None; the dictionary override: 4/64; inherit: the global 6/32; unknown: the default group; the 4-bit override refuses the runtime kernel while the global passes), the **malformed fields refused** (3 kv heads, a 1-tap conv, 0 hc count, a 1-gram, a PLE id past the layers), the **six-bit crossings** (setCode6 at a word boundary never moves the neighbors; the out-of-bounds refusals; the bit-by-bit reference over all 32 codes), the **affine matrix and expert-stack metadata** (k 64 from [8, 12]; the rank-3 stack's 4 experts at f32; the shape, precision and byte-count refusals), the **geometry refusals** (7-bit, group 16, an unaligned words count), and the **pleRef goldens** (eos 248044, the three multipliers, the 16 prime sizes from the 20M base, the cumulative offsets, and head_dim 256's scale 0.0625). Plus the **role table's completeness** (every entry's function inside its embedded source, every stem resolving at all 16 widths — 7, 9 and 10-16 included — the indexer trio present, no recorded paths, the gdn patch site embedded), the **-lanes twins** (every checked-in lane kernel has its no-tensor-unit twin with the constexpr shape block and colok), and the **gdn patch string exactly once** in the resolved text. |
| *(the port's gate)* | | | **Live on both machines, no GPU: 13 tests. A live-caught port bug: pleRef's multipliers ride `GOLDEN · (i+1)` where the constant times 2 or 3 overflows u64 in debug — upstream's `+%` wrap was dropped in the port; the pinned multipliers caught it (the port's arithmetic now wraps exactly where upstream's does).** The test's own tensor-header helper needed a static shape pool (the port's Header borrows); 16 slots. |

Gates: Mac 438 / 0, box 370 / 0. Clippy clean on flashnext and core.

## Ported (Phase 2, seventy-sixth tranche — the FlashNext snapshot pool)

The prompt cache's kept states: the pool, the parts layout, save and
restore.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/snapshot.zig` | 226 | `crates/flashnext/src/snapshot.rs` | **The kept states whole.** `capacity` (a state padded an eighth, in 32 MiB steps), the **`Pool`** (two buffers, `size` never past the budget a state fits, `fitting`'s no-half-waste rule, `fits`/`spare`/`trim` (the largest free goes), `take`/`give` (a dropped buffer waits for the next save), **`ready`** (a buffer for the next state — the last one's plus `more` — inside `room`, its pages touched 64 MiB a step until a request waits), the `Readied` report), **`bytes`** (36 DeltaNet states + 13 attention layers' keys, values and indexer keys at `at` rows + the n-gram tail), **`parts`** (the pieces in one order: the DeltaNet rows from the passed mark's slots or the live state pair, each sparse layer's five row spans, the head's five, the tail — from the passed mark or the live conv tail), **`save`** (the pass standing at `at` or its last call having passed it, a pool buffer, the copy, the State with the history), **`restore`** (the layout checked, the host mode, a clean model, the copy back, the position and history landed), and **`drop_state`** (into its pool). The parts' copy rides one command buffer through the engine's aliasing seam (the same one generate_from documents). The engine gained its `snap_pool` field and the accessors. |
| *(the port's gates)* | | | **Live: the pool's reuse** (a fresh padded buffer, a give and a same-size take serving free, ready's page-in stopping at the wait, trim to zero), the bytes math's two upstream pins (36·(CS_ROW+SO_ROW)+184,320 at zero tokens, 13·2304 a token), and the state's parts summing to its bytes in the copy's own check. The save/restore end-to-end lands with the qualify gate over the real checkpoint (the mark-keep loop closed: the engine's `passed` slot → the driver's keeps → save at the mark → generateFrom resumes from `st.at`). |

Gates: Mac 425 / 0, box 357 / 0. Clippy clean on flashnext.

## Ported (Phase 2, seventy-fifth tranche — the FlashNext engine)

The served family: the load, the GPU-side rounds' buffers, and the reply
loop — the single-Mac whole.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/engine.zig` | 1-917 | `crates/flashnext/src/engine.rs` | **The engine whole (the single-Mac half).** `load` (the admission check, the Run with fused_xsum/serial/xnew/dense/hc_up on and its shared event, the checked-in compile, the selection at MAXR, FZ_LANE/FZ_GDN's core-lane and fz_gdn pipelines — FZ_GDN=2's kept variant for GPU-side rounds, the checkpoint's shard files by the index's map, **the identity over the mapped shards refusing a pack from another checkpoint**, the pack cache built once beside the checkpoint (`packs_ready`'s head checks, the default draft vocabulary written in, `pack.build`), the reference values from config's pleRef and head_dim, **`Model::load`** — the 48 layers (hcOf/laneOf per kind, the checkpoint's 18 mlp tensors a layer, repack under xpack, the attention caches and indexer pools as fresh buffers), the mix/head/embed, the ple (its 24 table shards through `group` under the index's spelling, the values from pleRef), the Tmp at the exact sizes, the MTP head (the draft list through `draft_count`, its slots), Kc_shape/IDS_shape), the prompt and its sibling, **`rounds_buffers`** (the DeltaNet state pair: kept and per-window-row buffers wired into each linear layer's cs/so views, the kept-records under gdn_kept, the mark slots, the PLE tail pair, the arena, the 512-round token ring, the history, the per-width row/dims buffers, the MTP slots' absolute metadata views at MAXR−1+n (an absorb of n) and j (chained draft j)). `host_mode`/`gpu_mode` (the metadata views swap; GPU rounds read the arena). **`generate`/`generateFrom`**: the guards, the host mode, the reset, the prompt walk (chunk calls as two staggered segments past SEG_MIN, the marks inside each call with the cut, `chunk_marked`, the MTP keys per segment from its streams, the passed marks' keeps and the after), the first token, **the state copy into the rounds' buffers when the prompt pass flipped the pair**, the head's first drafts (mtpRun on the last prompt row, then the chains), the long-context catch-up (every complete block pooled, SEL_POOLED), the arena's round zero (the history, the positions, the kv meta), **the rounds pipeline**: four command buffers in flight, each waiting on the previous round's event signal, the kept states and conv tail copied between rounds, the window's drafts absorbed (slot MAXR−1+wp) and the chains re-encoded from the wids, the copy-drafts lookup over the history (lenient when copies land), pleIdsGpu, the selection's upper bound, windowEncode at the round's width, fz_accept's verdict into the ring, the drain reading the ring (keep, the copy flag, the match length, the tokens), the rates and the depth rule, the stop/length/cancel decisions. `warm` (the kernels' first launches on fixed tokens). The engine owns its Run/Model/Prompts for the process's life (Box::leak — the GLM engine's named-bridge precedent); the aliasing seam (upstream's *Run/*Model) is the generate loop's raw-pointer re-take, documented in place. The snapshot pool and the TP/follow halves are the next tranches (Phase 3 for the fabric). |
| `families/flashnext/pack_io.zig:307` | | `crates/flashnext/src/pack_io.rs  packs_ready` | The pack cache's freshness: both packs' heads check against the identity text. |
| `families/flashnext/marks.zig` (the Driver) | 43-135 | `crates/flashnext/src/marks.rs` | `mark_seg` (the segment a mark falls in), `hist_at` (the n-gram history at a mark), **the `Driver`** (toNext, inside with the MARKS cut, passed → the engine's slot with the callback, after, flush — the single-Mac half; the pair crossing is Phase 3), `Passed`, and `keep` (the slot set around the callback). Upstream's driver test ported whole. |
| `metal/encoder.rs  signal_event` | | | The rounds' pipeline signals the event per round (upstream command.zig:60  signal on a not-yet-committed buffer). |
| *(the port's gates)* | | | **Live: the marks' driver** (inside's cut at MARKS, toNext, the history's slide, the passed slot's set-around-callback, the flush after the first token, after's end-on-mark keep) and the linear index. The engine's GPU paths get their end-to-end with the real pack (the qualify gate next). **Live-caught on the way**: the ring reads as a fresh word view per round (the buffer's contents are the GPU's), and the sel/gsel RefCells took the Select out and back for the catch-up walk (the port's borrow rules want no alias while the model mutates). |

Gates: Mac 422 / 0, box 357 / 0. Clippy clean on flashnext.

## Ported (Phase 2, seventy-fourth tranche — the FlashNext prompt chunks)

The prompt path: the chunk buffers, the tensor-unit projections, the
experts sorted by expert, the staggered chunk walk, and the MTP head's
prompt keys.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/replay.zig` (Prompt half) | 2409-3388 | `crates/flashnext/src/prompt.rs` (its own module; upstream keeps Prompt in replay.zig — the port splits for reviewability) | **The prompt whole.** `buffers` (a chunk of PMAX rows: the projections' xs/g/u/a/ds, the attention's q/kout/iq, the experts' pair buffers, the DeltaNet scans' qn/kn/v/gg/beta/ys, the conv tail, the 8-part splitk's part) with its sibling; `init` (the tensor-unit kernels from fn_attn/fn_qmm6+fn_qmm6_b/fn_prompt through the frags headers, the glue check, **the DeltaNet chunk kernel patched at `SO[((size_t(r) * NV + hv)` to store only row R−1's state**, the pack_mlx projections and ple.kv loaded per layer, pack_mtp_mlx's three sets when present, the selection at PMAX rows), `sibling` (a staggered segment's own buffers/selection/queue). The launches: **`qmm`** (y = xW^T, 6-bit g32 in MLX's layout, 64- or 128-row tiles), **`gather`** (y[pairs, n] = x[slot]W_e^T over the sorted slots, 32/64/128-row tiles by the pairs), **`gather_gu`** (gate and up products and the activation in one pass), **`hc`** (normed, the down projection's 10,240-deep sum in 8 parts added in order, the act + inject, the up, the stream mix), **`moe`** (the router's logits, top-k, offsets, sort, row gather, the fused gate/up gathers, the down gather, the scatter, the shared expert dense), `copy_words`. **`prep`** (the chunk's host inputs: ids, positions, kv meta, and the n-gram ids with the eos tracking — eos rides the mix like any token). **The segments hooks** (begin's embed, layer-1's pre-wait with the conv tail's handoff, pre's pending MoE write + PLE block + the ahc, mixer's DeltaNet-with-marks or the three attention paths, post's branch write + mhc + experts, finish's grouped write and the head on the last segment's last row), **`chunk_marked`** (the staggered walk over up to MAX segments — the prep pass, the alternating DeltaNet slots, the marks per segment, the conv tail riding to the first segment, the run through the port's segments runner, the state/tail/history landing), `chunk`, and **`mtp_keys`** (the head's prompt keys from the streams, with the MLX pack or the dense rows). The pair chunk (speed-up mode) stays Phase 3 with the fabric; `classes` (the FZ_PROFILE timing harness) waits for the engine tranche that drives it. |
| *(the port's gates)* | | | **Live: the chunk buffers' layout** (every size the kernels index — the q at PMAX·24·256·2, the p at PMAX·16480·2, the ys at PMAX·6144·4, the splitk's cnt/off), **prep's n-gram arithmetic against the decode's** (the eos-free window matching ple_ids' mixes, and **live-caught: eos rides the mix like any token — 43·3 ^ 5·5 = 152, not the sh[1]-dropped 129**), and the marks' linear index. The GPU launch paths get their end-to-end with the engine tranche's real pack. |

Gates: Mac 421 / 0, box 357 / 0. Clippy clean on flashnext and core.

## Ported (Phase 2, seventy-third tranche — the staggered prompt segments)

The backend-neutral schedule and the metal runner any family's prompt
chunks ride, with the owned command-buffer plumbing they need.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/stagger.zig` | 180 | `crates/core/src/stagger.rs` | **The pure schedule**: MAX = 4 segments, `Wait` (pre or mixer), `rows`/`start` (near-equal, the first ones longer), `Call`/`next` (the fewest two-segment calls of `step` rows, each `min_rows` or more), `chunked`/`chunkRows` (whole serial chunks a segment), and **`drive`** — the hook order (begins; per layer, per segment in row order: pre, mixer, post, k waiting on k-1's post-mixer signal) over the `DriveHooks` trait. The three upstream tests ported whole: rows/starts/calls (the 70,001-token walk), the chunked grid's exact serial-chunk cut over seven lengths × four parts, and the schedule test's simulated queues (a wait passes only after the segment before signalled that layer; every layer's dependencies hold; the per-lane step counts exact). |
| `core/segments.zig` | 135 | `crates/core/src/segments.rs` | **The metal runner**: `Lane` (the segment's retained command buffer, its OPEN encoder — the hooks encode across hook calls — and a fence ordering the segment's encoders, the buffers being untracked), `run_committing` (the events between the lanes, the sync: fence update, encoder end, the buffer's wait-for or signal, a new encoder behind the fence; `every`-layer commits into `done`, the chunk's summed — or one segment's peak — GPU seconds; every lane committed, waited, failure-checked before a failure returns), and the family's hook surface (`SegmentsHooks`: begin/wait/handoff/pre/mixer/post/finish, `handoff` riding each layer's wait — the port's `Wait::Pre` cut). |
| `metal/sync.rs` (additions) | | | **The owned plumbing**: `CommandBuffer::from_queue` (a retained buffer on any queue), `commit` (a retained buffer's own), the `Clone`s (retain), and **`OwnedPass`** — an encoder on an uncommitted retained buffer (`computeCommandEncoder`, the same selector the metal crate's typed method sends), autoreleased into the caller's pool like the borrowed `ComputePass` (no extra retain/release), with `encoder()` and `end()`. `Gpu::queue()`/`Device::new_queue()`/`Queue` exported; `metal::pool` (the autorelease scope the runner wraps). |
| *(the port's gates)* | | | **Live on the Mac: the staggered run** — two queues, four layers, a trivial kernel writing each lane's buffer through every hook: each lane's final write lands (its last post), each lane's step count is exactly three encodes a layer + begin + finish, and the run's GPU seconds come back. **Two live-caught plumbing bugs on the way**: the encoder selector was `newComputeCommandEncoder` where this macOS (and the metal crate) takes **`computeCommandEncoder`** (the unrecognized-selector exception, pinned by the crash report's `-[AGXG16GFamilyCommandBuffer newComputeCommandEncoder]`), and the OwnedPass's Drop released an encoder Metal had already autoreleased — an over-release whose cascade killed the pool pop (the ownership now mirrors the borrowed path exactly). The retained-buffer and fence+event sync shapes have their own round-trip tests. |

Gates: Mac 418 / 0, box 357 / 0. Clippy clean on core and metal.

## Ported (Phase 2, seventy-second tranche — the FlashNext model over the pack)

The Model: the 48 layers' forward walk, the MTP head's layer, and the
bookkeeping the engine rides — with the DeltaNet step and the dense-lane
adapters beside it.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/replay.zig` | 1848-2409 | `crates/flashnext/src/replay.rs` (continued) | **The Model whole.** `reset` (the position, state pair and pooled counts to zero, the conv row, the n-gram history and conv tail zeroed), `keptState` (the replay records under GPU-side rounds with gdn_kept), `lane` (the xsum then the recorded launch; the dense-rows target and the core-lane adapters ride their flags), `hcProject` (the mma rows at 8 when the flag and rows>1), `grouped` (the MoE rows' norm gates; the TP combine is Phase 3), **`pleIds`** (the n-gram row ids [rows, 16]: the history rides in, eos restarts the segment, every ng's mix starts at sh[0]·mult[0] and xors sh[q]·mult[q] for q < ng — ng=2 mixes sh[1] too — modulo the table sizes plus the offsets), `windowMeta` (rows, matmul dims, positions, key counts, kv rows; GPU rounds leave them to fz_accept), **`window`** (the command buffer opened on the caller's pass, the encode, the finish, the picks read back), **`windowEncode`** (the embed, the 48-layer walk — the PLE layer's pending-MoE write then the n-gram gate and conv, each layer's hc pair, the DeltaNet or attention branch, the plain norm update, the mhc pair, the router, the experts, the probes — then the final mixer, the head, and the argmax), the DeltaNet and attention branches factored (`gdnLayer` with the kept/step/recorded paths, `attLayer` with the three selection paths: the GPU round's pool-abs walk, the host selection whose metadata lands before the parts launch, the dense default), **`mtpRun`/`mtpEncode`/`mtpMeta`/`mtpLayer`** (the head's layer whole: the embedding and hidden projections, the bcast add, the three hc classes, the attention with the cache write and the merge gate, the kept-row take at rows>1, the out projection, the router and experts, the grouped norm, the cut head through its ids), `mtpAbsorb`/`mtpChain`, **`keepRows`** (the state pair flips, the row lands, the pooled counts shrink to the kept blocks, the conv tail slides, the history moves). Plus **`DepthRule`** (3 → 6 → 8 by the landed rate; the pair keeps even windows 3/7) and **`copyDrafts`** (the longest suffix seen earlier, its tokens after the latest earlier occurrence). The port's `rows`/`shapes`/`sel`/`gsel` ride Cells/RefCells so the encoder stays a parameter (the engine contract); `submit_spanned` joined the metal crate (the finish's GPU span without an event). |
| `families/flashnext/gdn.zig` | 45 | `crates/flashnext/src/gdn.rs` | The DeltaNet window step on fz_gdn (fn_gdn.metal, byte-identical): `compile` (the xnew header + the FZ_GDN_REPLAY define), `step` (value heads [h0, h0+heads)), `stepKept` (the state in place, the previous window's record replayed). |
| `families/flashnext/dense.zig` | 96 | `crates/flashnext/src/dense.rs` | The core-lane adapters: `coreLayout` (6-bit group 32, f32 outputs under the group cut), the pipeline cache keyed by the wyhash of the layout, `source` (the core kernel's text), `tiles`, `recorded` (the recorded variant's N/K/SK parsed once), `project`/`lane`. The adapter test proves the core format, cuts, tile map and source text survive. |
| *(the port's gates)* | | | **Live: the bookkeeping against the buffers** — pleIds over a history of 100/101 and tokens 42/43/44 with eos 5 (the ng mixes and the modulo/offset arithmetic pinned, **live-caught twice**: my own test first forgot ng=2's sh[1] mix — 126 ^ 505 = 391, not 303 — then miscomputed the XOR), windowMeta's positions/counts/kv rows and the GPU-round skip, keepRows (the pair flips, the pooled counts shrink by the kept blocks, the conv tail's byte slides, **live-caught**: the history is tokens[0..keep] shifted — [10, 11], not the last two kept), reset, the depth rule's climb and the pair's even windows, copyDrafts (**live-caught port bug**: my first translation dropped the outer `len -= 1` — an infinite loop on no-match that hung the suite; upstream's `while (len >= min) : (len -= 1)` restored), and **one shared GPU per test process** (multiple MTLDevices deadlocked the teardown — the OnceLock the tests share now). The dummy model rides ~2000 real buffers. |

Gates: Mac 412 / 0, box 354 / 0. Clippy clean on flashnext, metal and
core (the pre-existing baseline aside).

## Ported (Phase 2, seventy-first tranche — the FlashNext runner's pieces)

The selection machinery, the loaded per-layer tensors, and the MTP head's
shape — everything between the runner's foundation and the model.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/replay.zig` | 1458-1847 | `crates/flashnext/src/replay.rs` (continued) | **The pieces the model assembles.** `catchSlot` and CATCH (the head's first-block slots: 64 words 256 bytes apart, one slot a sparse-attention layer plus the head); the typed `buf_i32`/`buf_f32` views (upstream's `slice(i32, n)` on shared storage). **`Select`** — the recorded pool/scores/select kernels found by name (the `_rel` pool refused), the scratch (each row's 512 best blocks' scores, keys, the complete/ends/counts/sparse metadata), `meta` (the per-row metadata from the position: sparse past 512 complete blocks with the counts' `4·TOP + e − 4·c` tail form), `catchLayer` (a layer's first block in its slot, dispatched to its own first block after the later layers' writes), `encode` (pool to the window's last complete block, score, select — the nax-scores tensor-unit pipeline when set), with the `PooledLayer` trait standing for upstream's anytype over the sparse layers and the head. **`GSelect`** — the same in GPU-side rounds, SEL_POOLED's layout and POOL_BLOCKS's coverage. `hcOf`/`laneOf` (the pack's seven hc tensors, the two lane tensors). **`Layer`** — a target layer's hc pair, lanes, the gdn or attention pieces, the 18 expert tensors, the conv states and recurrent states, the attention cache, the indexer's pooled keys. **`Ple`** — the n-gram head's projections, scales, conv, group starts, the 24 table shards, the input row, the history. **`Tmp`** — the 41 intermediates a window writes. `f32Buf`/`i32Buf`. **`Slot`** and **`draftCount`** (whole 64-row tiles up to the vocabulary — the shipped 79,616 and the CJK-widened 135,040 accepted, the rest refused). **`Mtp`** — the head's three hc classes, five lanes, its own attention cache and slots, the draft list. |
| `families/flashnext/marks.zig` | 8-32 | `crates/flashnext/src/marks.rs` | **The mark slots**: MARKS = 4 positions a prompt call can take its DeltaNet states at, `Slots` ([linear layer][mark] over CS_ROW and SO_ROW, the n-gram tails [mark][PLE_TAIL rows]), and the accessors (`cs_at`/`so_at`/`tail_at`). The Driver and the pair crossing ride the engine tranche (they take the Engine and the two-Mac fabric). |
| *(the port's gates)* | | | **Live: the selection's arithmetic and the slots** — catch_up_slots (every layer's dispatch reads its own first block after the later layers' writes), pool_blocks' coverage over 64 windows, draft_count's five pins, the small bufs writing through, **Select::meta's metadata over a sparse window** (the port live-caught my own test's roundings: 2056/4 rounds up to 514 and the last count is 2048), and the mark slots' [linear layer][mark] offsets at 36 linear layers. |

Gates: Mac 404 / 0, box 354 / 0. Clippy clean on flashnext (the
pre-existing baseline aside).

## Ported (Phase 2, seventieth tranche — the FlashNext runner's foundation)

The replay run's bones: the runner struct, the checked-in compile path over
the recorded kernels, and the launch helpers everything else rides.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/replay.zig` | 1-1460 | `crates/flashnext/src/replay.rs` | **The runner's foundation.** The constants re-exported from sources (the pinned D/WIDE/LAYERS/VOCAB/CAP/PLE_TAIL/GROUPS/MAXR/CS_ROW/SO_ROW and the rounds' ring words), `Buf` (a buffer with an offset, `at` riding it), `Entry` (an index tensor's fd and absolute offset), `Variant` (a compiled kernel with its argument order), `Site` (a role's launch shape over a shared variant), `Hc`/`Lane` (the loaded hyper-connection and lane tensors), and the `Run` struct — the index/variants/roles/shapes maps, the flags (rows, fused_xsum, serial, skip/hcskip, xnew/xpack/xfused/xsx/grouped/gskip, hc_up, gpu_round, prefetch, lane_new, the n-gram spelling), the glue and FZ_XNEW pipeline groups, the shared event. The compile-checked path: every role-table entry's variant compiled once from its embedded source by mangled name (deduplicated), the `-lanes` source substitution on a Mac without tensor units, the glue and select pipelines, the xnew header cut at the first `[[kernel]]` with FZ_PACKED riding it, and fz_hc_up compiled behind the recorded qa_hc_down_row header after the six constants prove out — a refusal downgrades to the row kernels with upstream's warn. The launch helpers: `bindV` (the variant's buffers in the recorded order, the `_shape`/`_strides`/`_ndim` metas reading the Run's shape buffers), `call`/`callAs` (the site lookup at the row count, the skip and hcskip knock-outs, the barrier unless serial), `callRows` (the recorded one-row launch with its row dimension scaled), `class` (the FZ_PROFILE bits), `hcProject` (the down then up, fz_hc_up taking 3-8 rows with its NDR inline), `repack` (FZ_XPACK's six sets, its own waited command buffer), `touch` (FZ_PREFETCH), `copyKept`, `denseTiles`/`denseRows` (fz_dense8/16 with the narrow K-slice split), `router` (fz_router under xnew), `experts` (the recorded pair, the fused one-launch form, the grouped form, the plain xnew pair — the TP split is Phase 3, the whole window this rank's until then). `readAll` is pread whole. Two named seams: **the encoder is a parameter, never a Run field** (the port's engine contract — the pass opens on the caller's Command), and the dump-plan path (`compile(dir)`) waits for a MappedFile port and stays unported. |
| *(the port's gates)* | | | **Live on the Mac: every recorded variant compiles** — `compile_checked` over the 49 embedded sources builds all ~200 variants and 1136 role sites, the variants dedupe by function name, the glue sink is 64 bytes, and the recorded qa_hc_up kernels carry the six constants so fz_hc_up compiles (hc_up stays on). The class bits pin (the eight launch classes, the head override, the mtp stem keeping the place bits), Buf.at's offset math, call_as's arity refusal naming the site, read_all's exact read and short-file refusal, and a **live-caught test bug**: the ComputePass's encoder must end before it drops (Metal's own "released without endEncoding" assertion — the port keeps upstream's requirement honest). |

Gates: Mac 397 / 0, box 354 / 0. Clippy clean on flashnext (the
pre-existing baseline aside).

## Ported (Phase 2, sixty-ninth tranche — the FlashNext role table and the generated sources)

The recorded dump's serve-launch table and the 49 kernel texts it points at.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/roles_gen.zig` | 1154 | `crates/flashnext/src/roles_gen.rs` | **The role table whole, translated mechanically** (the same generator approach the GLM kernel registry used): 1136 entries — every site the engine launches, its mangled kernel function, the checked-in file that holds it, the argument order the recorded variant binds, and the grid and threadgroup per width 1..16. The sites: the lane pipelines (`lane_qmm_bytes_grouped@att.o/att.proj/gdn.in/gdn.out/head/ple.kv`), the xsum pair, the attention kernels (parts/prep/merge_gate), the gdn pair, the hc norm trio, the indexer (pool/scores/select at the recorded budget), the ple trio, the router, the experts, the hc up/down row and mma variants, the embeds — each also under the `mtp:` stem with the MTP shapes. `entry` finds one site exactly; `entries_with_prefix` walks a place's widths. |
| `kernels/metal/flashnext/sources_gen.zig` | 57 | `crates/flashnext/src/generated_sources.rs` | The 49 recorded kernel texts embedded — the 41 files the table references plus their `-lanes` variants the no-tensor-unit recorder writes. The files already rode the port's `kernels/metal/flashnext/`; this tranche verified all 49 byte-identical to upstream and wired the `include_str!` embeds. |
| *(the port's gates)* | | | **Live: the table against the embeds** — the 1136 count, the 41 distinct files, all 49 texts embedded, every entry's mangled function name actually appearing in its file's text (a strong byte-consistency check the generator cannot fake), every site's width in 1..16, the exact-entry pins (the first line's function/file/inputs/outputs/grid/tg, and the meta-carrying `mtp:q4_attn_parts` entry's two shape names), the 16-width prefix walk, and an absent site None. |

Gates: Mac 392 / 0, box 354 / 0. Clippy clean on flashnext (the
pre-existing baseline aside).

## Ported (Phase 2, sixty-eighth tranche — the FlashNext packs built from the checkpoint)

The whole pack walk: the pure packing math, the per-layer decode tensors,
the MLX projections, the MTP head over the draft vocabulary.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/pack.zig` | 595 | `crates/flashnext/src/pack.rs` | **The pack builder whole.** The pure half: `tileWeight` (the lane pipeline's word permutation, rows tiled nt at a time, a group's words innermost), `packScales` ((K/GS, N, 2) bf16 (scale, bias) pairs, group-major over a row-concatenated stack), `f32ToBf16`/`bf16ToF32` (round-half-even; infinities keep their top half), `centeredScale` (the f32 round trip of decode's 1 + w, after the loader's −1 only when gamma is stored), `normsAroundOne` (gamma versus gamma − 1 from the attn hc_norm means: ≥ 90 % above 0.5 with the median in [0.75, 1.5] says around one, ≤ 10 % with the median in [−0.5, 0.25] says around zero, anything else refused as ambiguous; fewer than 8 layers decides nothing and stores around zero), `pleStarts` (8 groups of ceil(shards/8), each start the rows before it), `draftIdList` (sorted, padded to a multiple of 64 with the lowest unused ids, a pad past the vocabulary refused), `gatherDraftHead` (lm_head's rows gathered by the id list). The build half: `qlinear` (the checkpoint's quantized linear with its verified affine spec, group 128 refused — the halve-to-64 widen is unimplemented), `putLane` (`.wq` tiled + `.sbt` pairs; nt 64 only for 4-bit rows divisible by 64, else 32; mixed affine refused), `putHc` (the centered scale, the down members row-concatenated — the widths must agree within an hc, upstream records members[0].kw for the whole), `denseRows` (a gate stored bf16, or affine dequantized on the host as code·scale + bias per group), `putRouter` (the gate then the shared-expert gate), `putConvSlice` (channel-major [C, W], transposed from [W, 1, C], widened to f32 for the ple gate), `putMlxProjection` (`.mw`/`.ms`/`.mb` in the checkpoint's own layout), `putMtp` (the MTP layer's hc/att/router classes, its norms, the draft head), and `build` — the three packs: pack.safetensors (the decode layout over `openModelPrefix`, so a vision tower's rank-five entry cannot stop the walk), pack_mlx.safetensors (the prompt path's projections), pack_mtp_mlx.safetensors (independent of the draft vocabulary). A `Report` carries the walk's counts. |
| `core/checkpoint.zig:67  openModelPrefix` | | `core/checkpoint.rs  open_prefix` + `safetensors.rs  parse_prefix` | The prefix-filtered open: only the entries naming `language_model.` load, entries outside the prefix (and any that refuse to parse) skip at header time. |
| *(the port's gates)* | | | **Live: a synthetic 2-layer FlashNext checkpoint (gdn + attention, layer 0 the ple one, an MTP layer, hidden 64 / wide 256 / vocab 256, 8 n-gram shards under the `shard_` spelling) builds the three packs**, every decode tensor present in the walk's order with the shapes the pure math gives (gdn.in.wq [256, 12], its sbt [2, 256, 2], the draft head [128, 12] over the 128 padded ids), the mlx pack's 15 projections and the mtp mlx pack's 9, the source identity holding over the checkpoint and refusing a foreign text, and without a draft vocab the mtp tensors omit (the mtp mlx pack stays, it rides on cfg.mtp.layers). Plus the pure pins: tileWeight's permutation and packScales' group-major pairs, the centered scale's round trip both ways, the draft vocab's sort/pad/refusals, and the bf16 conversions' round-half-even (the tie rounds to the even mantissa). **Four live-caught test bugs on the way**: the packScales pin had row-major source confused for group-major, the bf16 tie was computed at 2^-16 instead of 2^-8 (mantissa bit 15 of the word), the draft pad ids sort into the whole list, and the synthetic fixture's U32 words were one byte wide. |

Gates: Mac 391 / 0, box 353 / 0. Clippy clean on flashnext, core and
safetensors (the pre-existing baseline aside).

## Ported (Phase 2, sixty-seventh tranche — the FlashNext pack identity)

The pack bytes' source identity: the write/read-back and the refusal
that keeps a pack from another checkpoint out of the engine.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/pack_io.zig` | 335 | `crates/flashnext/src/pack_io.rs` | **The pack file's identity whole**: `Out` (the tensors resident until written), `put`, `write` (the `__metadata__` tf_source recorded in the safetensors header, the data_offsets accumulating), `writeJsonString` (the escapes), `ShardId`/`MappedShard`/`hashBytes` (sha256), `identityString` (the index hash, then each shard's name, size and header hash by name), `identityFromMapped`/`sourceIdentity` (the index bytes plus each shard's header-only hash), `checkSource`/`checkSourceMapped` (the pack's tf_source against the identity text, refused with upstream's log line), and the port's `read_pack` (the pack read-back for the tests). The `PackError` carries the io/json/bad-pack refusals. A live bug caught: the write's head was missing its outer closing `}` (the JSON parse hit EOF at the head's end) — fixed and pinned by the round-trip test. |
| *(the port's gates)* | | | **Live: the pack round-trips** (the write's source recorded, the read-back's entries matching dtype/shape/bytes), the identity check passes for the same text and refuses another, the JSON escapes hold, and the identity text sorts its shards by name with the index hash first (an absent index says so). The mapped identity over the bytes matches the fs path. |

Gates: Mac 385 / 0, box 347 / 0 — the pack identity is pure and running on
both machines. Clippy clean on flashnext (the pre-existing baseline aside).

## Ported (Phase 2, sixty-sixth tranche — the FlashNext runner's constants and sources)

The replay run's pinned dimensions and the three embedded Metal sources the
whole family compiles against, extracted from replay.zig's head.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/replay.zig:18-28` | 11 | `crates/flashnext/src/sources.rs` | The runner's constants: D 2560, WIDE 4D, LAYERS 48, VOCAB 248320, CAP 262144, PLE_TAIL 9, GROUPS 8, MAXR 16, CS_ROW/SO_ROW (the DeltaNet conv and recurrent state rows), and the GPU-side rounds' arena layout (RING_WORDS 20, AR_HLEN/AR_WORDS/AR_POS/AR_NK/AR_KV/AR_ABS_*/AR_CHAIN/AR_CHAIN_STRIDE). Pinned by test. |
| `replay.zig:43-250  glue_source` | 207 | `kernels/metal/flashnext/fz_glue.metal` + `sources.rs  GLUE` | The replay run's glue kernels extracted byte-for-byte: fz_kv_write (the KV cache's writes), the two argmaxes (plain and ids-resolved), fz_bcast_add, fz_ple_ids (the PLE table's ids through the eos segments and the seed multipliers), fz_copy_kept, fz_mtp_take, fz_accept (the GPU-side round's verdict: the keep walk, the ring entry, the history append, the next rounds' metadata blocks), fz_lookup (the copy-draft suffix match, one threadgroup), the expert repacks, and fz_touch (the prefetch). |
| `replay.zig:254-800  xnew_source` | 546 | `kernels/metal/flashnext/fz_xnew.metal` + `sources.rs  XNEW` | The full-width routed and shared experts (FZ_XNEW): fz_xgu (the gate/up through the 6-bit codes and the simd top-k routing) and fz_xdown — the recorded arithmetic at FZ_PACKED. |
| `replay.zig:808-881  hc_up_source` | 73 | `kernels/metal/flashnext/fz_hc_up.metal` + `sources.rs  HC_UP` | fz_hc_up — the hyper-connection's up projection for windows of 3-8 rows at the recorded kernels' bits: the down partials summed per threadgroup, qa_hc_up's one-row sums, the sigmoid times the normed stream, the streams' sum. |

The sources extract mechanically from the upstream file (the Zig multiline
strings minus their `\\` prefixes), so a regeneration re-extracts — the
same rule as the generated registries.

Gates: Mac 383 / 0, box 345 / 0 — the sources' entry points and the
dimensions pinned on both machines.

## Ported (Phase 2, sixty-fifth tranche — the FlashNext marks' pieces)

The small pure pieces around FlashNext's prompt pass: the affine metadata
proofs, the call log, and the header-checked weight views.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/affine.zig` (the metadata half) | 65 | `crates/flashnext/src/affine.rs` | The affine shape the headers prove: `matrix` (ranks 2/3, u32 weights against bf16/f16/f32 metadata, the byte counts exact, the shapes aligned, k = scales·group, the word counts), `Shape` (experts/n/k/words/groups/dtype), `code6` (the 6-bit code at an index, across the word carry), `code` (the unaligned byte reader for any spec.bits width), `setCode6` (the masked write with the carry). The port's `Header` carries the byte count the Entry's begin/end pair carried. Pinned: the shape arithmetic over ranks 2 and 3, and the codes' set/get round-trip across the carry. |
| `families/flashnext/call_log.zig` | 34 | `crates/flashnext/src/call_log.rs` | FZ_CALL_LOG: up to 16 calls noted (rows, parts, wall ms at upstream's 125/3 ns a mach tick, GPU ms), the rest counted; the one-line log in upstream's shape. The mach tick helper is the crate's (`engine_mach_now`, zero off macOS). |
| `families/flashnext/weights.zig` | 75 | `crates/flashnext/src/weights.rs` | The header-checked reader: `plain` (the exact dtype/shape), `floating` (bf16/f16/f32 only), `matrix` (raw floating storage accepted at the exact shape; u32 weights demand the quantization block's spec and the trio whose headers prove the declared shape — upstream's `DisabledPackedProjection` when the block disables them), `bodyReadout` (embed or lm_head), `hc` (the norm plus the down/up/inject mix matrices at the wide and lowrank widths). The views borrow the checkpoint's shards. |

Gates: Mac 382 / 0, box 344 / 0 — every piece pure and running on both
machines. Clippy clean (the pre-existing baseline aside).

## Ported (Phase 2, sixty-fourth tranche — the FlashNext foundation)

The next family in the plan opens: model_type qwen4_exp's checked
declarations, the index admission, and the core lane-projection module its
replay records drive.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/affine.zig` | 92 | `crates/flashnext/src/affine.rs` | The affine specs: bits 2-8 (not 1/7), groups 32/64/128, the packed-words arithmetic (k·bits/32, k a group multiple), and `checkFlashKernel` (6-bit group-32 only — the runtime's format). The port's pin: the supported sets, the words arithmetic, the kernel refusal. |
| `families/flashnext/config.zig` | 369 | `crates/flashnext/src/config.rs` | **The declarations whole**: model_type qwen4_exp alone, the text_config fallback, the quantization block (either spelling, mlx/affine methods), the rope_parameters checks (default type, the partial-rotary factor, the mrope section sums), every required/optional field with upstream's exact refusals, the mtp block (kinds by layer_types, the source layer, the rope theta), the layer_types walk (linear_attention / sparse|full_attention), the PLE layer ids, the eos list (root's generation ids beside the text's), the shape/ngram/rope post-checks, and `pleRef` — the 16 prime table sizes with offsets and the seed-splitmix multipliers, eos from the text config. `quantization` — the affine spec a path's tensors read, through every alias with conflicting aliases refused. The parse's borrows restructured for the port: the fields collect into locals while the tree borrows, and the Config builds at the end (upstream keeps the parsed tree alive the same way). |
| `families/flashnext/index.zig` | 122 | `crates/flashnext/src/index.rs` | The index admission: safe shard basenames (no dot-leading, path separators, non-safetensors), the required name walk — embed/lm_head matrices, the hyper-connection mixers, every layer's MoE/gate/shared/switch projections plus its attention's (linear vs sparse by kind, the indexer's), the PLE layers' tables under the index's own ngram spelling — with the runtime walk checking each affine matrix's spec against the 6-bit/32 kernel. `admit` vs `admitRuntime` (the generic pack reader admits more). |
| `families/flashnext/load_admission.zig` + test | 28 + 126 | `crates/flashnext/src/load_admission.rs` + `tests/load_admission.rs` | The load check (config read, the global spec, the runtime index walk) and **the fixture test ported whole** — the checked config/index fixtures embedded byte-identical, the four-bit refusal before any weights or cache, the accepted text+MTP walk, the global group refusals, the five overrides that cannot bypass the runtime format, the unquantized norms and vision overrides that do not reject supported text kernels, and the generic four-bit index admission outside runtime. The human refusal's words pinned. |
| `src/core/lane_projection.zig` | 384 | `crates/core/src/lane_projection.rs` (macOS) | **The affine lane projections on the tensor units** — no family dependency, the module FlashNext's replay records drive: `Format`/`Layout` (the validations: bits 4/6/8, groups 32/64/128, the SK ≤ 32 and PF 1/2 schedules, the group cuts, the tile ranges, the threadgroup memory), `source` (the nine defines + the tile map + the core source), `pack` (the exact byte copies of MLX affine W/S/B into the kernel's layouts, the overlap refusals), `regBlock` (the tensor op's right-input register order, verified code by code), `RegOrder` (the lane_order GPU rewrite over a fresh queue), and `Projection` (the tf_lane/tf_lane_reg/tf_lane_pair pipelines over the tensor units — `simd_width` 32 and the threadgroup check — with tf_lane_sums and its buffer when `precompute_sums`, `encode`/`encodeSums` with the sums dispatch, barriers, and the per-call buffer checks). The metal crate gains `Pipeline::simd_width`/`max_threads` and `Encoder::barrier` (upstream's command.zig barrier, buffers scope). Upstream's three tests ported (the layout refusals, the pack bits across every format, the reg order per lane), plus the port's live gate: the projection compiles and encodes a row against the host's affine sums (tensor units — this Mac pre-M5 skips, like upstream's TensorUnitsRequired). |
| *(kernels)* | | | `core/lane_projection.metal` and `core/lane_order.metal` verified byte-identical in the tree; the FlashNext fixtures (`fixtures/config.json`, `fixtures/index.json`) copied byte-identical. |

Gates: Mac 380 / 0 — the lane-projection trio, the affine pin, and all
seven admission tests live — box 342 / 0 (the pure foundation runs there
too; the lane projections are macOS-gated). Clippy clean on flashnext and
core (the pre-existing baseline aside).

## Ported (Phase 2, sixty-third tranche — the GLM backend)

The family behind the lane core: the rounds' and the prompt cache's faces
over the engine and its slots.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/glm/backend.zig` | 340 | `crates/glm/src/backend.rs` (macOS) | **The family's lane face whole.** The upstream vtables become the port's two trait impls: `lanes::Backend` (prefill — the greedy-only refusal, the slot take, the mirror begin, the reuse restore, the chunk walk with the cancel and the marks; first — the position check and the pick's ring handle; queue — the ahead one-token round; read; verify — the shared windows' checks and layout, the mirror window words, the picks' read-back into `sampled` and the held drafts + tokens into `drafts`' tail; keep; draft — the tree refusals, the first-token feeds, the check before the mirror hears of them) and `lanes::Snapshots` (bytes, save by owner stream, the restore refusal — the prompt pass restores itself — drop_saved, reclaim, the learned write/read/forget through the slots, `writes_learned`/`reads_learned`). `facts` — the pinned shape's model surface (exact width 16, first copy 4, the four drafts, the one-Mac cost tables; the pair's tables kept for the fabric tranche). The mirror sends are the port's no-ops by construction (upstream's `e.ep orelse return` — the engine never has a peer until the fabric tranche). The scratch windows/drafts are call-scoped locals (upstream's reused ArrayLists; the port's borrows need the shorter lifetimes). |
| *(seams)* | | | The backend owns the slots (the server builds one over the engine); the snapshot bridge's `Saved` box holds the map's stable pointer (upstream's thin `*Snap` itself). The verify's `drafts` shape is the lane core's `rows − 1` — the held drafts then the window's tokens fill its tail, upstream's two memcpys exactly. The three gpu tests that set GLM_LAYERS share a test env lock (the env is process-global). |
| *(a live bug, caught and fixed)* | | | The direct_io test's read buffer was a plain `Vec` — O_DIRECT requires an aligned user buffer, and the box's allocator stopped returning one for the new binary (EINVAL). The test now allocates page-aligned on the heap (a Vec plus the aligned interior span; the first attempt's 1 MiB stack array overflowed the test thread). **The box's O_DIRECT read path is back live-green.** |
| *(the port's gates)* | | | **Live on this GPU: a stream drives through the lanes' Backend trait** — prefill, the first token's handle, a shared window's verify (the read-back shape against the lane core's `rows − 1` drafts), the keep, the drafts, a queued round, the release — **and the learned-state round trip**: a save through the Snapshots trait, its file written, read back at the saved position, and forgotten. The model facts pin. |

Gates: Mac 368 / 0, box 334 / 0 — the direct_io O_DIRECT path live-green
again on the box — clippy clean on the touched crates (the pre-existing
baseline aside).

## Ported (Phase 2, sixty-second tranche — the GLM slots)

The slot manager: every stream's caches, the prompt chunks and shared
windows they run on, the keeps that settle rejected rows, the drafts every
stream's head takes at once, and the queued-round ring the server reads
tokens from.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/glm/slots.zig` | 568 | `crates/glm/src/slots.rs` (macOS) | **The slots whole.** `Win`/`Draft`, `Slot` (slot 0 copies the engine's state — upstream's value copy; the refs are handles, so every cache is shared — the rest `initState` sharing the engine's KDA projections), `Slots` (the snapshot map, the learned-pair disk state, the gather planes, the open command buffer, the launch/ahead pair, the digest, the 64-handle ring with its retained command buffers, the ordering fence). `init`/`resident`/`save`/`restore`/`usable`/`overwrite`/`probe` (a fixed prompt's state hashed through slot 0 — the pairwise build check), `write_snap`/`read_snap`/`drop`, `free`/`begin`/`chunk_rows`/`chunk` (the prompt chunks with the head's absorbs, the decode path below 16 rows), **`window`** (the shared forward over every stream's rows — the out-of-step refusals, the pending+held+host-tokens layout, the gather copies, the spin flush, the GLM_WINDOWS log in upstream's format, the picks' digest), `ring_put`/`ring_get`/`drop_ring`/`queue_round` (the fence-ordered ahead row, its pick a handle), `keep`/`settle`/`settle_all` (the rejected rows replayed out of the KDA states), **`check_drafts`/`draft_all`** (the depth-sorted streams, one absorb over all their rows, the chained level loop through mtp's layer/drafts, the holds), and `release`. |
| *(seams, documented in place)* | | | The slots borrow the engine (`e: &Engine`) and own their states in frozen boxes (the engine's named bridge, per-slot); the open buffer's encoder is re-derived per call from the stored pass; the settle's replays encode into the open buffer exactly where upstream encodes them. `CopyIndex` gains `items()` (upstream's public `ctx` slice). |
| *(a live bug, caught and fixed)* | | | The metal `completed()` probe hardcoded the wrong `MTLCommandBufferStatus` (1 = enqueued; completed is 4) — the spin flush span forever, a hang at the first window. Fixed with the enum's real order and pinned by the slots' live test. |
| *(the port's gates)* | | | **Live on this GPU: a stream's whole life through the slots** — the engine load (the subset's plan line), the prompt in chunks with the head absorbing each row, a shared window (the digest hashed, the length accounting exact), the keep, the drafts (the head's absorbs and chained levels), a queued round read back through its handle, and the release. Both upstream refusal shapes stay in place; every encode runs over the real kernels. |

Gates: Mac 367 / 0, box 334 / 0 (the slots are macOS-gated and compile out
there), clippy clean on glm/core/metal (the pre-existing baseline aside).

## Ported (Phase 2, sixty-first tranche — the GLM engine)

The engine: load, prepare, begin/finish, sync, and one greedy reply —
plain pipelined rounds, drafted rounds with the copy-draft window, the
prompt in windows or tensor-unit chunks.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/glm/engine.zig` | 580 | `crates/glm/src/engine.rs` (macOS) | **The engine whole.** `Reason`/`Result`/`Out` (the anyopaque context becomes the port's `Out` trait; `Quiet` the unread outputs), `load`/`loadWith` — the envs in upstream's order (GLM_ROUTE, GLM_DRAFT_VOCAB with the four-row round-down, GLM_CUTS, GLM_COPY clamped to 8, GLM_RANKS, GLM_CHUNK clamped to the window range), the config parse, the model hash, GLM_LAYERS/GLM_MTP, the load limit, `planBytes`, the MTP-lean retry in upstream's exact words, the GLM_DRY refusal, the OverMemoryLimit refusal in upstream's full format, the state and scratch, `prompt_ids`/`pick_ring`, the prompt chunks at `chunkHeight` (GLM_PROMPT/GLM_CHUNK), `prepare` (the KDA decay rates through exp_f32), and the warm-up reply (GLM_NO_WARMUP). `begin` (the event wait encoded on the command buffer before its encoder opens — upstream's exact order, the port's `Command` type), `finish`/`finishBy` (signal, commit, the committed tick, the spin variant, the span, the failure's event release), `sync` (the 120 s wait), `copyRow`, `rankAt`/`margin` (the bf16 logit reads), `u32s`, and **`generate`** — the prompt walk with the chunk path and the MTP head's absorbs, then the round loop: keepKda + the flip, the copy-draft window arithmetic (`longest` at 8, the expected-tokens-a-ms race against the MTP round), the mtp run + chains with the rank log, the backbone + head over R rows, the keep walk, the ranks/margins/hist updates, and the four-way quit. |
| `families/glm/plain_rounds.zig` | 84 | `crates/glm/src/plain_rounds.rs` (macOS) | The pipelined plain rounds: `plainRound` (the first round waits on the shared event, the pipelined ones on the round fence; the token copy through copy_u32; the backbone + head; the fence update; launch_signaled), `waitRound` (wait, the span, the failure's event release), `run` — the ahead window's flip, the two-deep ring in `pick_ring`'s halves, the encode/gpu/gap accounting, the quit with the extra round waited out and flipped back, and `PipelineStalled` when the ring cannot continue. |
| `families/glm/load_plan.zig:31-45` | 15 | `crates/glm/src/load_plan.rs` `least_arena`/`chunk_height` | The deferred counting halves unblocked: the dry arena's count (`state::init` on `Arena::dry` + the tallest `chunk_bytes`) plus `cap·4 + 256`, and the chunk-height walk over the five heights (expert parallel keeps one exchange's rows). macOS-gated with the engine that calls them. |
| *(the port's fourth named bridge)* | | | **The engine's self-borrows**: upstream's `Engine` owns every half and its pointers alias it; the port's engine boxes its halves and freezes their addresses at load — the gpu, the kernels and the arena leak (`Box::leak`, one per engine, alive for the process like upstream's engine-held device and queue; the leak is what makes the borrowed lifetimes expressible), the weights/state/scratch/prompt boxes drop in `Drop` before the gpu's objects, and every accessor (`w`/`s`/`sc`/`prompt_ids`/`pick_ring`) rebuilds its borrow per call from the frozen addresses. The state's mutations upstream does through `*Engine` are the port's `&self` accessors (the engine's single-threaded sequencing, documented at each). The `mach_absolute_time` clock keeps upstream's 24 MHz divisor (Apple CPUs' timebase). |
| *(a live bug, caught and fixed)* | | | The metal `Command` type wrapped its command buffer in an autorelease pool that popped before the pass ran — the buffer released under the engine's feet, a SIGSEGV at `prepare`. The port's encode scopes run on threads without pool pops (upstream's engines keep a pool around the whole encode); `command()` now leaves the buffer autoreleased on the encoding thread, and the engine's live test pins it. |
| *(the port's gates)* | | | Pure: **the written config parses back to the pinned shape** (the fixture's config.json — every field including the `full_attn_layers` map), on both machines. **Live on this GPU: a loaded engine generates** — the real load (the subset's 5.23 GB plan line in upstream's words), the MTP-lean check, the prepare, and a full 8-token reply through the pipelined plain rounds with its accounting exact. |

Gates: Mac 366 / 0, box 334 / 0 (the config round-trip runs there; the
engine is macOS-gated and compiles out), clippy clean on the touched
crates (the pre-existing baseline warnings aside).

## Ported (Phase 2, sixtieth tranche — the fence and the sync substrate)

The engine tranche's substrate: MTLFence for ordering untracked work, the
shared event both sides signal, and the retained command buffer that keeps
and drafts commit ahead of the next window's encoding.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/core/fence.zig` | 24 | `crates/metal/src/encoder.rs` `Fence` + `crates/core/src/fence.rs` re-export | MTLFence: `newFence`, the encoder's wait and update, released on drop; the core re-export keeps the family imports where upstream's `@import("../../core/fence.zig")` puts them. |
| `src/metal/sync.zig` | 35 | `crates/metal/src/sync.rs` `SharedEvent` | The 64-bit counter both sides signal and wait on: `signaledValue`, the host `set`, `waitUntilSignaledValue:timeoutMS:`, `newSharedEvent` on the device. |
| `src/metal/command.zig` (the half the engines use) | 26 | `crates/metal/src/sync.rs` `CommandBuffer` + `ComputePass::launch` | The retained command buffer: `wait`, `failure`, the GPU execution span (`GPUStartTime`/`GPUEndTime`, host seconds), `encodeWaitForEvent`/`encodeSignalEvent`, and `ComputePass::launch` — end, commit, retain — the keeps-and-drafts-committed-ahead shape slots' `launch`/`land` pairs run on. Live gate: a committed-ahead buffer lands with its span readable and the event's host round-trip holds. |

The engine tranche follows on this substrate: `engine.zig` (580),
`slots.zig` (568), `backend.zig` (340), `plain_rounds.zig` (84),
`checks.zig` (226) and `glm.zig` (28) — the family's capstone, porting
together as one tranche (the slot manager drives the engine's encodes and
vice versa; upstream's own mutual imports say so).

Gates: Mac 364 / 0, box 333 / 0, clippy clean on the touched crates (the
metal crate's one `needless_range_loop` and the `block` future-incompat
are the pre-existing baseline).

## Ported (Phase 2, fifty-ninth tranche — the attention checks, snapshots and prompt chunks)

The golden numbers for the attention kernels, the slot state's envelope, and
the prompt chunk path: matmuls on the tensor units, the sorted route, the
KDA block passes, the sparse MLA, and the prefill kernel set shared with
nemotron.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/prefill_kernels.zig` | 139 | `crates/nemotron/src/prefill_kernels.rs` (macOS) | The prefill kernel set: every `[[kernel]] void` entry in each of the twelve embedded files (8 prefill + 4 ops, all byte-identical in the tree), one library a file with MLX's options, templated entries skipped, later files' definitions winning. GLM's prompt path launches its three sort kernels by full name. Upstream's three tests ported: the name scanner (order and slices), the empty source, and the live compile of every source with GLM's sort kernels present. |
| `families/glm/attn_check.zig` | 221 | `crates/glm/src/attn_check.rs` (macOS) | **Both golden gates live**: the prompt chunk's tensor-unit sparse attention and the MLA absorb, each against the row kernel **and an fp64 host** — the softmax over the listed keys (dense, 2,048-distinct-with-an-invalid-tail, ten-among-gaps and empty lists) and the per-head fp32 weights — with upstream's tolerances (a bf16 step, floored at 2⁻¹⁶ of the largest) and its verdict: >99% of outputs byte-equal the row kernel's, at most 2 bf16 steps apart. |
| `families/glm/snapshot.zig` | 95 | `crates/glm/src/snapshot.rs` (macOS) | The slot state's envelope: `Snap`, the per-layer KDA bytes and MLA prefixes (`bytes` by residency), the GPU copies both ways (the live slot's on the way in, slot 0 on the restore; the resident home's MLA prefixes), `blocks`, the file path and the half-file read/write. The restore's host-side half is the port's `Restore` (upstream mutates through `*State` inside `copy`; the context borrows the state immutably while it encodes, so the slot reset and the positions land between encodes — the GPU reads neither until the next window). Gates: the byte formulas pin, and **a live round-trip** — a patterned state snapshots and restores through the GPU's own copies, the odd layers' slot-1 data landing at slot 0 exactly as upstream's restore reads it. |
| `families/glm/prompt.zig` | 506 | `crates/glm/src/prompt.rs` (macOS) | **The chunk path whole**: the five heights, `Chunk` — every buffer upstream's `Prompt` carries, the decode scratch copied with its stream fields pointed at prompt-sized ones (three shared regions, yf's planes, the MTP head's rows in the streams) — and `Prompt` (the prefill kernels + the engine's matmul pipelines) deref to it. `chunk_bytes` on the dry arena (`Arena::dry`, added this tranche with upstream's counting semantics: `max(len, 16)` a buffer). The launches: `params` (the 16-entry i32 array), `run` (MLX's group capped to the grid), `qmm`/`qmmAt`/`qmmF32` over core/affine_mm, `gateUp` (the gather-SwiGLU), `swiglu`/`add`, `shared`, `moe` (the EP by-rows exchange, the one-Mac gather + combine), `route` (the fused router, then the three sorts), `kdaChunk` (blocks of half a chunk: f_b and g_b on the tensor units, prep, the in-place recurrence, the post norm and conv window), `unabsorb` (kv_b's value half as a batched dense product), `selectKeys` (the tensor-unit block scores in passes of 256 rows), `mla` (the NAX absorb, the dense/sparse key-list split, the sparse kernel), **`backbone`** (the chunk walk with its capture points), and **`mtp`** (the head's cache writes). Gates: the heights pin and **the dry count equals the live init's arena take exactly**; **live, a 64-row chunk through the prompt backbone and the MTP head over the real kernels and the synthetic zero checkpoint** — every tensor-unit matmul, sort, KDA pass and sparse attention submitted clean. |
| *(state's dry mode)* | | `crates/glm/src/state.rs` | `Arena::dry` — upstream's counting arena, its takes pointing at a 16-byte anchor (upstream's `undefined` id), never dereferenced; `leastArena` and `chunkBytes` read `bytes`. |

Gates: Mac 363 / 0 — the two attention golden gates, the prefill compile
with GLM's sorts, the snapshot round-trip, and the chunk smoke all live on
this GPU; clippy clean on core, glm and nemotron (the `block`
future-incompat is the pre-existing transitive); box 333 / 0.

## Ported (Phase 2, fifty-eighth tranche — the GLM forward: encode, MoE, MTP)

The encode surface: a window of 1-16 rows through the backbone, the MoE
block and the MTP draft head, every launch in the Python family's decode
arithmetic.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/glm/ep.zig` (surface) | 439 | `crates/glm/src/ep.rs` | **The exchange surface only**: the `Ep` trait's ten methods with their upstream signatures cited (`group`, `begin`, `localize`, `outputs` — the port's `moe_route::Outputs` is that record — `send`, `sendRows`, `receiveRows`, `reduce`, `argmax`, `receive`), and `PROMPT_ROWS`. The MCDMA-backed `Ep` — the windowed slots, the flag and posted words, the `glm_ep` launches, the service thread — is ported in the two-hundred-twenty-third tranche (`ep.rs`'s `McdmaEp`, implementing this trait; the engine's wiring in the two-hundred-twenty-fourth). `ep.zig`'s other import, flashnext's `tp_settings.zig`, rides `crates/flashnext/src/tp_settings.rs`. The single-Mac path is identical: `ep` is `None`. The trait's methods take the shared `&self` (a context copy shares the ep; the implementation keeps its exchange counter interior — upstream's `*Ep`). |
| `families/glm/forward.zig` | 508 | `crates/glm/src/forward.rs` (macOS) | **The encode whole**: `Ctx` (the clone where upstream copies it for `withState`; `Seg` and the segments out-param), `Part`'s 29 launch names (comptime `bit` as the table lookup) and `Class`'s twelve bits, `snap` (the capture appends), `bind`/`shape`/`size`, `qmv`, `rms`, `scale`, `embed`/`embedRows`, `boundary` (the hyper-connection mix over core/hc, the in-place expand), `kda` (the stacked projection kept for replays, each segment's fused step, the out-projection), `kdaStep`, `mla`/`mlaKeys`/`mlaAttend`, `indexWeights`, `attend` (the dense/sparse split at index_topk), `mlaCache` (keys, indexer, gates, the pool blocks), `absorb`/`unabsorb`, `attendDense`, `attendSparse`, `attendBlocks` (the `apart` values/marks split), `selectKeys`, `attendIndexed`, `denseMlp`, **`backbone`** (the layer walk with its capture points), `head`/`headOver` (the TP2 vocabulary half), `keepKda`/`keepKdaAt`, and `flipKda` — the port's `&mut State` method, called between encodes exactly where upstream mutates through `*State`. |
| `families/glm/moe.zig` | 178 | `crates/glm/src/moe.rs` (macOS) | The MoE block: the by-rows and per-expert EP paths, the fused plain path (`route` + `both` + `combine_0` — the shared expert as the gathers' last slot), the unfused path, `route` (the fused core route with the scratch's `rl` lists, or the cast/router/top-k), `experts` (part 1 shared, part 2 routed), `both` (the one-row-round two-outputs variant), `halfExperts` (the by-rows halves), `gateUp`. |
| `families/glm/mtp.zig` | 76 | `crates/glm/src/mtp.rs` (macOS) | The draft head: `run`, `layer`, `absorb` (embed, the two norms, eh_proj — `qmv_kda_out`, the same shape), `finish` (the plain MLA + the layer's whole MoE with `ep` cleared — "every Mac holds the MTP layer's experts whole"), `drafts` (the draft-vocabulary head), `chain`. |
| *(seams)* | | | The state's mutations through `*State` upstream (positions, the KDA slot flips) are the port's `&mut State` calls between encodes. `paced_read` gains a `#[doc(hidden)]` wait-limit seam for the encode smoke: the floor (`max(8 GB, 3% of RAM)`) exceeds a 16 GB dev Mac's free pages always — upstream's real-load safety for the big serving Macs — so the smoke shortens only the wait; the reads still pace through the stages and F_NOCACHE. |
| *(the port's gates)* | | | Pure: every Part and Class name resolves to its own bit (upstream's comptime guarantee). **Live on this GPU**: a real load of the synthetic sparse checkpoint (subset(2) + the MTP layer, ~4.9 GB through the paced reads and transforms) then a window through `backbone`, the LM head, a later window on the sparse path, and the MTP round with its whole-expert MoE — every bind, dispatch and pipeline live, submitted without a Metal failure (~9 s). |

Gates: Mac 354 / 0, clippy clean on core and glm (the `block`
future-incompat is the pre-existing transitive); box 333 / 0 (the
macOS-gated modules compile out).

## Ported (Phase 2, fifty-seventh tranche — paced reads and the GLM weights)

The weight loader: every tensor's place from the shard headers, the layout
taken buffer by buffer, the copies and transforms on worker threads through
paced, uncached reads. `planBytes` unblocks with it.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/core/paced_read.zig` | 62 | `crates/core/src/paced_read.rs` (macOS) | Checkpoint reads that keep out of the page cache and wait for free memory: the 16384-byte page alignment, the per-thread stage, `floor` (3% of RAM, at least 8 GB), `freeBytes` (`vm.page_free_count` × page size), `waitForRoom` (2 ms sleeps up to the limit), `read` (page-aligned preads through the stage, the end-short span rule). The stage is a wrapped Vec at an aligned offset (the drop stays the Vec's own). Live test: a paced read returns the file's bytes through F_NOCACHE. |
| `families/glm/weights.zig` | 537 | `crates/glm/src/weights.rs` (macOS) | **The loader whole.** `Q4` (w/s/b, `wBytes`/`sBytes`), `Hc`/`Kda`/`Mla`/`Dense`/`Moe`/`Layer`/`Mtp` (the tagged unions as Rust enums), `Weights` (the slots past `run` are placeholders; upstream leaves them undefined). `Loader`: `src`/`expect` with upstream's refusal lines verbatim, `begin`/`take` (256-aligned, the too-small panic), `copyTo`, `plain`, `fixed`, `q4`/`q4Rows` (stacked by rows, the lo/all windows, pad-tile room), `q4Cols` (the column-span transforms), `plainRange`, `experts` (whole/rows/cols by `own`/`inter`, the MTP layer's every-expert rule), `hc`/`kda`/`mla`/`layerBytes`/`expertBytes`/`layer` (the conv transform's extra parts and channel arg), `index` (the weight map in insertion order, per-shard headers through the safetensors crate, the vision tower skipped, `lm_head.` admitted beside the prefix). `runCopies`: shards opened O_RDONLY + F_NOCACHE, the copy pool then the transform pool on `threads` workers plus the calling thread, each under a paced stage. `load`: embed, the head by `vocabPart`, the norm, the first `c.run` layers, the MTP layer when its `eh_proj` is stored, and the dry plan print in upstream's words. |
| `families/glm/load_plan.zig:23` | 6 | `crates/glm/src/load_plan.rs` `plan_bytes` | `planBytes` unblocked: the dry load's byte count. |
| *(port seams, documented in place)* | | | Upstream's `Weights` owns its buffers and holds refs into them in one struct; the port splits [`WeightsStore`] (the boxes, byte count, the dry take anchor — upstream's `undefined` id, a 16-byte buffer the plan never reads or counts) from [`Weights`] (the borrowed tree), the engine holds the pair like the state's Arena. `Transform` (weights_fix) carries its destination as a raw address + length (the GPU spans cross the transform threads). The transform pool's allocator sizes the real scratch. |
| *(the port's gates)* | | | **Live**: a synthetic sparse checkpoint over a `subset(6)` config — every tensor the pinned shape names, headers real, data holes — a dry load checks every name, dtype and shape, takes the whole layout (a short `layerBytes`/`expertBytes` would panic in `take`), finds the MTP layer, and prints the plan in upstream's words (17.90 GB for the six layers and the MTP head); the refusals print upstream's lines for a missing tensor and a bent shape. Pure: `paced_read`'s byte round-trip on the real fd. |

Gates: Mac 352 / 0, clippy clean on core and glm (the `block`
future-incompat is the pre-existing transitive); box 333 / 0 (the
macOS-gated modules compile out; the pure surface is unchanged).

## Ported (Phase 2, fifty-sixth tranche — the GLM kernel registry)

The pipeline registry: 54 Metal libraries compiled at run time on eight
worker threads — the 32 generated kernels, the glue, the latent attention,
the core modules of the fifty-third tranche, and the source-edited shared
and fused MoE variants.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `kernels/metal/glm/*.metal` | 34 files, 229 KB | `kernels/metal/glm/*.metal` | Copied byte-identical (`cmp`-verified), with the six root sources (`glm_glue`, `glm_attn`, `glm_kda_prompt`, `glm_sparse_nax`, `glm_absorb_nax`, `glm_index_nax`, `glm_ep` for the ep tranche) and `ops/{softmax,embed_norm}.metal`. |
| `kernels/metal/glm/kernels.zig` (generated) | 34 defs | `crates/glm/src/generated.rs` | The generated registry, extracted mechanically from the upstream file (keys, mangled function names, `include_str!` sources) — no hand transcription. |
| `families/glm/kernels.zig` | 327 | `crates/glm/src/kernels.rs` (macOS) | **The registry whole.** `route_shape` (4096/288/8), `igate_shape` (the indexer's key gate, bf16 out), `hc_shape` (4096/20/1000). `Kernels` — every field in upstream order (the arrays: `hc_core` [4], `router` [16], `mm_bf16`/`mm_f32` the affine Pipes). The 54 jobs in upstream's exact order — the combine at slot +19 — so **`source_hash` (Wyhash 0x6b over every source) is byte-identical**; it is part of a learned prompt state's identity. The source edits: the shared expert's template instances, the fused gather's `pick_slot` replacement with its refuse-when-unapplied checks, the one-row-round variants (4→2), the combine's `(TOPK + 1) * D` edit with its own refusal. Eight spawned workers plus the calling thread over scoped threads, each job under its own autorelease pool (upstream's `Job.run`); the port's jobs compile into their own vectors and `load` moves every pipeline into the struct in one explicit walk (upstream writes through comptime-typed slots into the uninitialized struct — the port needs no unsafe for it). |
| *(the port's gates)* | | | Pure: the 32 job keys exist in the registry, the function counts line up with the pipeline counts (upstream's comptime refusal), the glue names are distinct — runs on the box too. **Live on this GPU: all 54 libraries compile, every pipeline exists, and two loads hash identically** (the determinism a learned prompt state depends on). |

Gates: Mac 349 / 0, clippy clean on core and glm; box 333 / 0 (the pure
registry test runs there; the macOS-gated registry compiles out).

## Ported (Phase 2, fifty-fifth tranche — the HC boundary and the GLM state)

The scratch's first carve size is `hc.partBytes`, so the hyper-connection
boundary module ports into core first (it is another family's too — the
hc_boundary kernel belongs to the core set). Then the state itself: the
Arena, the sequence's KDA/MLA caches and the 54-field scratch, the table
every remaining engine layer carves against.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/core/hc.zig` | 62 | `crates/core/src/hc.rs` (macOS) | The hyper-connection block boundary in two launches: `Shape` (stream width a multiple of 1024, Sinkhorn iterations, the eps in 1e-9), `partBytes` (24 mixes and the squares per 1024-column slice, pure), the four entry points (`expand_mix`, `first_mix`, `split`, `expand_inplace`), `inPlace` (one buffer for both, by buffer identity), `boundary` (the expand with partial sums then the in-place split, `f32` eps inline at 5), `expandInPlace` (width/4 threads a row, so width ≤ 4096). Upstream's shape test ported. The record upstream passes anytype is the port's `Boundary` struct (`fn` is Rust's keyword: the packed-norm field is `fn_packed`). |
| `weights.zig:7-17` (Ref) | 11 | `crates/core/src/moe_route.rs` `Ref::at`/`Ref::addr` | The canonical ref gains upstream's own two methods: `at(bytes)` (the same buffer `bytes` in — the engine's every carve view) and `addr()` (`contents() + off`, for the state's resets). |
| `families/glm/state.zig` | 219 | `crates/glm/src/state.rs` (macOS) | **The sequence state and the scratch, whole**: `MAX_ROWS` 16, `MAX_MLA` 12 (the backbone's 11 then the MTP head's), `MAX_KDA` 34. `Arena` — shared-untracked buffers of at least 16 bytes, zeroed, bytes counted; the port boxes them (upstream copies `mtl.Buffer` handles, which cannot move) and hands refs past the borrow guard (the buffers are never removed). `Carve` — 256-aligned takes. `Kda` (the fp32 state pair, the bf16 conv-state pair, `cur`, the replayable projections), `Mla` (keys/ik/ig/pool), `State::reset` (the pinned shape's hardcoded zeroings, upstream state.zig:74-75). `stateBytes` — the pure count. `initState` — the KDA carve with `share`'s projections, then each MLA layer's own carve. `Scratch` — **all 54 fields in upstream order**; `scratch_sizes` — the 55-entry table transcribed row by row (the stream pair `x` takes two); `init` — one buffer, one carve, every field consumed in declaration order (upstream's comptime `flat` walk, explicit). Upstream's "the scratch sizes line up with its fields" test ported as the size pin: the struct is exactly 55 refs wide. |
| *(the port's live equivalence gate)* | | | Upstream's `Arena.dry` counts `leastArena`'s bytes through the real init path; its only user ports with the prompt layer. The port counts the same numbers through `stateBytes` + the scratch total, and a **live test on this GPU proves it**: a real `init` for cap 4096 hands out exactly `state_bytes` plus the 256-aligned scratch total — about 450 MB of zeroed shared buffers carved in the upstream order. |
| *(seams, documented in place)* | | | The fixed `kda`/`mla` arrays fill with the first carve base before `initState` overwrites the real slots (upstream leaves them `undefined`; the pinned shape makes every slot real — 34 and 12 exactly). `Arena` holds the port's `Gpu` (buffer creation lives there; upstream holds `mtl.Device`). `Kda.cur` is `u8` (upstream's `u1`). |

Gates: Mac 347 / 0 (hc's shape test, the scratch field-count pin, and the
live carve-equivalence test on the GPU), clippy clean on core and glm; box
333 / 0 — the macOS-gated modules compile out and the portable tests are
unchanged.

## Ported (Phase 2, fifty-fourth tranche — Wyhash and the GLM load plan)

The cluster exchanges model identities between the two Macs, so the port
needs Zig's own Wyhash byte-exact before GLM's load plan can hash the
checkpoint. The load plan's limit half ports whole this tranche (it is pure
arithmetic and runs on both machines); the counting halves port with the
layers they count.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `zig/lib/std/hash/wyhash.zig` | 269 | `crates/core/src/wyhash.rs` | **`std.hash.Wyhash`, byte-exact** (v4.2 final, Zig's variant): the same secret, rounds, the-last-sixteen rule and the 48-alignment rule; `init`/`update`/`final` (idempotent through the shallow copy) and the one-shot `hash`. Zig's own tests port: the seven wyhash reference vectors and "iterative maintains last sixteen"; the port adds a 400-case split matrix (every split of lengths across the 4/16/48 boundaries must agree with the one-shot) — the shape `modelHash` streams in. **The box runs these too**, so both machines pin the same digests. |
| `families/glm/load_plan.zig:10-20` | 11 | `crates/glm/src/load_plan.rs` `model_hash` | The checkpoint's identity: `Wyhash.init(0x474c4d)`, the config bytes then the whole `model.safetensors.index.json`. Upstream maps through `mtl.MappedFile`; the port maps through memmap2 — same bytes, and the function stays portable. The port's own live test: idempotent, changes when either half changes, and a pinned two-part digest exactly the way `modelHash` streams. |
| `families/glm/load_plan.zig:48-69` | 22 | `crates/glm/src/load_plan.rs` `Limit`/`limit_for`/`to_gb` | The one-Mac load limit: 70% of RAM in GiB read as GB (`179_200_000_000` at 256 GiB — the f64 product rounds exactly), or GLM_LOAD_LIMIT_GB's GB up to min(RAM, the GPU's working set); `source()` names the origin; text that isn't a finite number above zero refused (`BadLoadLimit`). Upstream's test ported whole — all seven refusals ("abc", "0", "-5", "nan", "inf", "1e400", "12GB"), the cap at the working set, the 183.5 GB case, RAM unknown refusing everything. Runs on both machines. |
| `families/glm/load_plan.zig:71-88` | 18 | `crates/glm/src/load_plan.rs` `load_limit` (macOS) | `sysctlbyname("hw.memsize")` (zero on any failure — a zero limit refuses every load), GLM_LOAD_LIMIT_GB from the environment (non-UTF-8 values arrive lossy; both refuse the same), and upstream's three log lines verbatim: the refusal, the passes-the-working-set note, and the past-the-default warning that names the macOS stall risk. macOS-gated like the Metal family it serves; calls the metal crate's `max_working_set`. |
| *(deferred, tracked)* | `load_plan.zig:22-45` | — | `planBytes` ports with `weights.zig` (it calls `wts.load` in dry form); `leastArena`/`chunkHeight` with `state.zig` and `prompt.zig` (the Arena, the chunk heights and `chunkBytes` they read). |

Also cleared this tranche: affine_mm's `bf16`/`f32of` helpers are its
tests' (cfg'd), and glm/snapshot_file's stray `Path`/`Write` imports from
T52 are gone.

Gates: Mac 344 / 0, clippy clean on core and glm (the `block`
future-incompat is the pre-existing transitive); box 333 / 0 — **the
wyhash reference vectors and both load-plan tests run on the box too**, so
the peer-exchanged digest and the limit arithmetic are pinned on both
machines.

## Ported (Phase 2, fifty-third tranche — the core Metal kernel modules GLM binds)

GLM's engine layers (moe, forward, prompt, ep) bind three core Metal
modules no family had needed before: the MoE router, the affine-quantized
matmuls, and the nax.h fragment inliner every prompt kernel compiles
through. flashnext and nemotron's Metal prefill use the same modules, so
they port into core once, macOS-gated like the metal crate they bind.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/metal/command.zig:155` | 2 | `crates/metal/src/encoder.rs` `dispatch_groups` — `dispatchThreadgroups:threadsPerThreadgroup:` | The whole-group dispatch the core kernel modules launch with (grids that count threadgroups, not threads). The port's `Encoder` had only `dispatch` (dispatchThreads) until now. |
| `src/metal/device.zig:55-65,119-126` | 14 | `crates/metal/src/device.rs` `generation`/`tensor_units`/`generation_of` | The applegpu_gN generation probe (`respondsToSelector:` guards the Metal 4 `architecture` selector, the name parses) — `tensor_units` is g17+, the M5 and later; `frags.source` branches on it. |
| `zig/kernels/metal/core/moe_route.metal`, `core/affine_mm.metal`, `nax.h` | 22,145 + 6,512 + 7,239 B | `kernels/metal/core/{moe_route,affine_mm}.metal`, `kernels/metal/nax.h` | Copied byte-identical (`cmp`-verified), embedded with `include_str!` where upstream has `@embedFile`. |
| `src/core/moe_route.zig` | 74 | `crates/core/src/moe_route.rs` | The MoE route in two launches for 1-16 rows: `Shape` (the exact shape refusals), `source` (the four defines, `TF_OUT_T bfloat` only when asked), `logits` (a 4-expert block a threadgroup), `Args`, `Outputs` (the nine selection outputs — picks, weights, ids, members, count, mine, theirs, counts, word), `select` (sigmoid + bias top-k, ties to the lower id, both Macs' groups for experts `own`), `pack` (the router's [q][m][i][tm][tn] permutation). **`Ref` is named here**: upstream's structural `.{ .buf, .off }` records that every core kernel bind takes — the family layers alias it (upstream's own name is `weights.zig:7 Ref`). Upstream's shape/permutation test ported. |
| `src/core/frags.zig` | 83 | `crates/core/src/frags.rs` | The prompt kernels' fragment layout: `source` inlines nax.h (`#include "../nax.h"` replaced) and prefixes `TF_SIMD_FRAGS` on GPUs without tensor units; `check` compiles the two-way MMA probe (A B^T and A E) and compares exact small-integer sums from the host — `FragsError::FragLayout` carries the device's name in upstream's words. `check` takes the port's `Gpu` (upstream takes device and queue separately; the port couples them). Upstream has no test here (the check runs at glm's engine open) — the port adds its own live gate that runs it on the open GPU. |
| `src/core/affine_mm.zig` | 304 | `crates/core/src/affine_mm.rs` | x W^T for affine-quantized W on the tensor units: `Format` (bits 4/8, group 32/64, bf16 or f32 out), the eight entry points (row sums, dense, gathers by tile height 32/64, scattering gathers, SwiGLU gathers), `Args`/`Strides` (extern, Zig's field defaults in the port's `Default`), `row_sums`/`row_sums_at` (x pitch `ld`), `dense`/`dense_batch` (n rounded to 64, the batch pitches), `gather`/`gather_to` (tile height by rows/experts, scatter by whether a destination was given), `gather_glu` (the 32-row-tile threshold at 200 rows). Both live tests ported whole: the exact-sum f64 host references with upstream's tolerances (4e-6·mag for fp32 order, one bf16 rounding for the batch), the empty expert, partial tiles, rows reversed through the scatter. |
| *(test-port bug, live-caught)* | | | Upstream's `for ([2]usize{ ex, 0 }, 0..) |use, pass|` binds element-then-index; the port's `.enumerate()` yields index-then-element — the first write swapped them, so "pass 1" checked expert 1's weights against the gathered output and the assert fired at (4,64) with a later format's sum. The GPU was right all along (Python replay of the xorshift stream reproduced the buffers byte-for-byte and confirmed the reference); the fix is `(pass_i, use_) in [ex, 0].into_iter().enumerate()`. Lesson recorded: enumerate order is a porting hazard wherever Zig iterates `.{a, b}` with an index. |

Gates: Mac 339 / 0 — the two affine exact-sum tests **live on this GPU
over all four formats** (4/64, 4/32, 8/64, 8/32; gathered bf16 + fp32,
dense bf16 + fp32, the reversed scatter, the empty expert), the moe_route
shape/permutation test, and frags' nax.h layout check live as its own
gate; clippy clean on core and metal (the `block` future-incompat is a
transitive pre-existing). Box 328 / 0 — the modules are macOS-gated like
the metal crate, and the box workspace still compiles whole with the
target-gated `tensorfold-metal` dependency on core.

## Ported (Phase 2, fifty-second tranche — the GLM snapshots, mirrors and weight fixes)

The GLM family's second tranche: the checksummed snapshot envelope
(core, never ported — the learned halves' and the peer's underpinning),
the versioned GLM half-file over it, the speed-up-mode command codecs,
and the weight-load rewrite kernels.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/core/snapshot_file.zig` | 66 | `crates/core/src/snapshot_file.rs` | Learned snapshots carry a SHA-256 of their entire header and payload; exact length is required on admission — `write` (header, payload, digest, fsync), `read` (the exact size, the digest checked, the payload pread at the header's length). Upstream's one test mirrored over std::fs: bit flips, header changes, truncation, legacy files and extra bytes all refused. |
| `families/glm/snapshot_file.zig` | 45 | `crates/glm/src/snapshot_file.rs` | The GLM learned halves' versioned envelope: the 24-byte Head (magic GLMT, version 1, position, bytes), the atomic `.part`-then-rename write with the unlink on failure, the exact-head read (a changed position or bytes refused before the digest). Upstream's test mirrored. |
| `families/glm/mirror.zig` (the codec half) | 14-66, 200-240 | `crates/glm/src/mirror.rs` | Speed-up mode's slot commands, the word codecs: **`windowWords`/`readWindows`** (rank 0's digest, then each window's slot, pending, held count and host drafts — the drafts pointing into the words) and **`draftWords`/`readDrafts`** (each stream's slot, prompt-absorb flag, depth and follow), every out-of-step length refused. The 20-command `Kind`. Both upstream tests mirrored. The follow/apply halves (the engine's rank-1 loop, apply's command dispatch over Slots and the learned-disk commands) ride with the engine and slots tranche. |
| `families/glm/weights_fix.zig` | 81 | `crates/glm/src/weights_fix.rs` | The weight-load rewrite kernels, index arithmetic exact: **`hc_pack`** ([og 6][tm 4][i 16][sgn 8][lane 32][tn 4] -> [og][sgn][lane][i][tm][tn] — the HC indexer's packed mix), **`router_pack`** (packed[q][thrM][i][tm][tn] = router[4q+tn][32i+4thrM+tm]), **`conv`** (the [q|k|v][channel][tap] bf16 taps -> [tap][3·channels] fp32, the TP2 channel slice across three part tensors), `to_f32`, `cols` (the column slice), `transpose_bf16`. The port's `read_span`/reader abstraction replaces the fd preads; the conv's per-part buffers hold in their own scope (the borrow checker restructured upstream's stack buffer per part — the arithmetic unchanged). |

Gates: Mac 335 passed / 0 failed (the two snapshot suites, the mirror
codecs' two, the earlier GLM tests and the whole workspace), clippy
clean on both crates; box 328 / 0 — **the half-file test green with
real fsync'd files** on the box's ext4.

## Ported (Phase 2, fifty-first tranche — the GLM family's foundation)

The GLM-5.3-Flash family's first tranche: the exactly-pinned config
and the peer-disk reservation — both pure, both with upstream's own
tests. The `--device`/`--segments` flags (the CUDA path's own, the
fifty-first's follow-up) land here too.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/cli.zig`'s --device/--segments | 255-266 | `crates/cli/src/serve.rs` (Linux-cfg'd flags) + serve_cuda | Upstream's own parse and refusals ("a GPU ordinal from 0", "a count from 1"); the named-refusal lines in serve_cuda's messages now name `--device`/`--segments` when the flags set them, exactly upstream's `named` rule. |
| `families/glm/config.zig` | 287 | `crates/glm/src/config.rs` | The exactly-pinned shape: the 45-layer backbone (34 KDA, 11 MLA, the MTP layer), the projection arithmetic (kdaProj 24896 = 3·width + 2·dim + heads; xProj; qrProj), keyWidth/attnBlocks, vocabPart (the TP2 half), countKind/kindIndex; **`parse`'s exact-shape refusal** (every field against the defaults, `n_group`/`topk_group` 1, `qk_rope_head_dim` 0 or absent) and the splits — `subset` (a check's first-n layers), **`splitRows`** (expert parallel by rows, 64-row multiples), **`splitHeads`** (TP2's half KDA heads — f_a and g_a whole), `split` (routed experts' halves). All five tests mirrored. |
| `families/glm/learned_pair.zig` | 117 | `crates/glm/src/learned_pair.rs` | A peer's disk reservation: `need` (u64::MAX while it cannot tell — pending, backoff, or a failed read), `reserve` over the Admission's floor and shortfall and the rank's own cap (the learned dirs' total included), `finish`'s idempotent rollback (a lost reply accepted). All three tests mirrored — the third's real identity dirs over learned_dirs' own total/removeOther. |

**Live-caught port bug (T27's learned_dirs):** Zig's
`std.fs.path.dirname(".")` is null, so `rootOf(".")` falls to "." — but
Rust's `Path::parent(".")` returns `Some("")`, so the port's
`root_of(".")` handed `total` an empty path that failed NotFound, and
the pair tests' `need` over "." returned u64::MAX. The pair test
caught it (it needs `need(".", ...) == 1`); the fix is upstream's own
empty-parent rule. Also: the Admission's `set_retry_at` test seam
upstream reaches by field write (Zig tests share the module) became a
`#[doc(hidden)]` setter.

Gates: Mac 331 passed / 0 failed (323 + the five config tests and
three pair tests, less the one shared lane count), clippy clean on
both crates; box 324 / 0 — **the box's real-identity-dir pair test
green** (the rank-cap rule over learned_dirs' own files).

## Ported (Phase 2, fiftieth tranche — the CUDA serve path)

The Linux branch of `tensorfold serve`: the whole native/cuda.zig open
half — the memory plan, the family open, the admission, the cache, the
lane host — wired behind the same server the Metal family runs on.
**The Linux binary now compiles the full CUDA path** (the box's
workspace build and its 316 tests green with it in). With it every
file of the CUDA target is ported: `native/cuda.zig` (open + Host),
`native/cuda_memory.zig`, `families/nemotron` whole, and the serve
branch that drives them.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `native/cuda.zig` (the open half + Host) | 298-403 | `crates/cli/src/serve_cuda.rs` + serve.rs's Linux branch | **openWith**: the window (the model's, the flag inside it — Negative/NoNative/PastNative in upstream's words), the device and the segments from TF_CUDA_DEVICE/TF_CUDA_SEGMENTS (the flag tranche wires --device/--segments; the variables carry them, `setting`'s flag side None), the device-count refusal, the context, the capability, the captured-kernels pick (TENSORFOLD_CUDA_KERNELS=native, a captured folder, or the missing-aot.json refusal), **the pool** (unified requires the validated meminfo; the reserve and limit with their variable problems), the weights-vs-room refusal in upstream's full format, the family open, the streams (**`admit`**: auto serves what fits, a fixed --parallel refuses, NoStream names the window and the room), the cache budget, and **the startup line** — CUDA sm_X device N (name): model X GiB; N streams at once, ... — upstream's own words. **Host.serve**: the lane config from the facts, the engine over the **bound backend** (the context made current on the calling thread — the port's Bound wrapper over the trait, upstream's vtable wrappers' whole), the host with the device-memory read, the cache, the lone driver, and the same HTTP wiring the Metal path runs. |
| `native/cuda.zig` (the memory read) | 131-134 | `crates/cli/src/serve_cuda.rs`'s read_memory | The device counters as /v1/memory: active/cache/peak/pinned over `cuda.usage`. |
| `native/cuda.zig` (the tests) | 405-441 | native_decisions.rs's tests | The /proc/meminfo live read (Linux, the box — green), the chip classes, the families, the variables, the windows. The #291 cancel integration test is the port's lanes engine.rs test's own — the fake backend's tranche already covers the flow. |

Supporting: the lanes crate's **LaneHost gained `with_memory`** —
upstream's memoryFn (lane_host.zig:217), None by default exactly as
the port had it; the CUDA path sets it. The Box's clippy (1.98, first
install) flagged three of the older tranches' Linux-only lines and one
of the port's own (uring's manual Default → derive; direct_io's CStr
byte literals → c""; learned_disk's platform-typed casts allowed) —
all fixed; the box's touched-crate clippy is clean.

Gates: Mac 323 passed / 0 failed, clippy clean on every crate touched;
box 316 / 0 and the workspace builds with the full CUDA path; the
meminfo live read and all six admission tests green.

## Ported (Phase 2, forty-ninth tranche — the native family interface)

The family's `open` whole — the Loaded that owns the boxed engine, its
lanes backend (through the raw bridge), the reuse target and the
carveout — plus the prompt-cache snapshots bridge and the two-word
refusal explanations. With it, the nemotron family's port is whole
from config to native open: every file of
`zig/src/families/nemotron/cuda*.zig` now has its Rust counterpart.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/cuda_native.zig` | 121 | `crates/nemotron/src/cuda_native.rs` | **`Loaded::open`**: the carveout first (TF_CUDA_CARVEOUT with the MiB option, the card from TF_DRM_CARD, the refusal and the startup lines exact), the engine (graphs on, the segments), the head and **both draw modes' graph sets** — the greedy from Engine::init's capture, the sampled with a placeholder rule (each stream uploads its own at prefill), the head captured under each — then the lanes over the engine and the measurement. The Loaded answers the native server's questions: the backend, the facts, the rows (16 drafting, 1 not), the stream bytes, the free-streams constant, the reuse target, and the lone driver. `Snaps` bridges the target into the lanes store's family face (the raw copy in the store's box, the NotAtMark and CopyFailed mapped), and **`explain`** carries the two refusals in words (the context window, the GPU out of memory). |

The port's Loaded owns everything through the one bridge shape the
tranche before established (the boxed engine, the Cuda and the target
holding its address; the carveout dropped after the engine). The
`lone` upstream exposes as a function pointer the port calls as a
method — the same run, the Loaded in scope.

Gates: Mac 323 passed / 0 failed, clippy clean on the crate; box
316 / 0. The serve wiring (the Linux branch that opens this Loaded
behind the LaneHost, as the Metal family's does on macOS) is the last
remaining piece of the CUDA path.

## Ported (Phase 2, forty-eighth tranche — the lone driver and the memory admission)

The lone-stream driver and the CUDA memory plan — the family's own
`run` over its backend, and the pure arithmetic the native open gates
every request through. **Live on the Ubuntu box: all six of the
admission suite's tests green, including the host's own /proc/meminfo
reading whole and parsing.**

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/cuda_lone.zig` | 45 | `crates/nemotron/src/cuda_lone.rs` | A lone drafted stream as `tensorfold run` decodes it: the opening (the prompt pass, its first token committed), the rounds loop (a copied chain or the head's drafts verified, the depth rule reading each level's confidence, the commit with its landed count), the hand-over when yield says so — the whole decode until finished or handed. |
| `native/cuda_memory.zig` | 170 | `crates/nemotron/src/cuda_memory.rs` | The memory plan whole: **`meminfo`** (MemTotal/MemAvailable in bytes, the malformed and duplicated rows refused, `0`/`>`-than-total refused — upstream's refusal matrix mirrored test by test), `Pool::room` (the reserve, then the cap less what the engine holds), `floor` (unified: at least 4 GiB, a tenth; discrete: 1 GiB, a 32nd), **`reserveBytes`/`limitBytes`** (the floor's least up to the pool's size; the 2^64 boundary case exact), **`admit`** (free streams use no room; auto serves what fits; a fixed --parallel refuses; zero refuses), `cacheBytes` (16 GiB else the flag, never past the streams' room), `counts` (unified requires the validated host counts). Five upstream tests mirrored, plus the Linux live /proc/meminfo read. |
| `native/cuda.zig` (the decision half) | 33-98 | `crates/nemotron/src/native_decisions.rs` | The open's pure decisions: **`chip`** (TF_CUDA_DEVICE's ordinal, its capability as the gate's class name), `envNumber` (unset or empty the default, anything but a whole number refused — the unit error named), **`contextWindow`** (the family default inside the model's window, 0 for the model's, never past it — Negative/NoNative/PastNative), `setting` (the flag, else the variable, else the default; the problem line naming the variable), **`modelContext`** (config.json's max_position_embeddings, text_config's first), `weightBytes` (the safetensors' bytes). Four upstream tests mirrored (chip class, variables, windows) plus the text_config-first rule pinned. |
| `families/nemotron/cuda_lanes.zig` (the engine shape) | — | (refactored) | Cuda now holds the engine as the Loaded's raw bridge — upstream's `e: *Engine` made plain, with the same invariant `with_head` documents — so the family's Loaded can own both the boxed engine and its backend (the native open, the next tranche, boxes them together). The accessors carry the SAFETY notes; the borrow-splitting sites (the pinned span's download beside the engine's fields) read through the bridge in one statement each. |

Live-caught while porting: the first meminfo port returned None on a
trailing blank row (the tests caught it — upstream's tokenizer skips
them); the `Costs` move in `depthRule`'s callers needed `Copy` (upstream
copies by value); and the engine-behind-Cuda borrows that the Loaded
could not hold (the self-referential shape) resolved by the raw bridge,
exactly upstream's pointer.

Gates: Mac 323 passed / 0 failed (310 + cuda_memory's five and the
decisions' four, less overlaps), clippy clean on every crate touched;
box 316 / 0 — **the live /proc/meminfo read green**.

## Ported (Phase 2, forty-seventh tranche — the drafts and lane-backend layers)

The draft-decode machinery and the Backend over the engine — the
family's whole compute stack above the engine, plus the two core
modules it draws on.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/core/draft_depth.zig` | 104 | `crates/core/src/draft_depth.rs` | The depth rule: `Costs::measured` with the **pooling pass** (each extra row's ms pooled so it never rises with rows — the adjacent-sum merging), round4, `row`; `DepthRule` (keep/more by P^power against tokens-a-ms times the row's cost, or a floor), the modeled-cost `done`. The test mirrored. |
| `src/core/copy_index.zig` | 159 | `crates/core/src/copy_index.rs` | Copy drafts' search over a context: the token-positions map, `longest` (latest of equal length), **`chain`** (the continuation of the latest earlier 8-match, none shorter than 8), and all three of upstream's tests mirrored — including the 200-context fuzz against plain scans, driven by the port's xorshift (the contract holds for every context). |
| `families/nemotron/cuda_drafts.zig` | 142 | `crates/nemotron/src/cuda_drafts.rs` | `Rounds` (the copied chain or the head's chain verified in one window; the accept count as the longest matching prefix), `queue`/`depth` (the rule reads each level's confidence before drafting the next), `decode`'s loop (the eos stop inside the sampled window, the count clamp), and **`Drafter`** (the given-17-costs shape or a measurement here; greedy calibration power 2, every draft depth). |
| `families/nemotron/cuda_decode.zig` | 71 | `crates/nemotron/src/cuda_decode.rs` | prefill + serial_decode: the drafter, the serial-graph loop (`lookahead` deep, `done` events a ring, the history read by position, the parity/keep bookkeeping), or the eager steps. |
| `families/nemotron/cuda_lanes.zig` | 332 | `crates/nemotron/src/cuda_lanes.rs` | The Backend over the engine: the stream→lane map (the engine's own sequence while free — its rounds replay the graphs — else a new seq), `facts`/`measure`, **`prefillFn`** (the reuse restore or a fresh pass, the keep hook at the marks, the first token's logprob row from the mapped words), `first/queue/read`, **`verifyFn`** (positions checked, the window verified, the held drafts downloaded past the sampled, the logprob rows read from the mapped slots) and **`verifyShared`** (Engine.verifyShared over the parts; per-part ids staged as raw spans, the logprob kernel at each part's first row, the pinned drafts and picks read back), `keepFn/draftFn/release`, `handOver`. The vtable's errors ride the lanes `Error::Backend` with the family's own words — upstream's anyerror over the vtable. |
| `families/nemotron/cuda_costs.zig` | 139 | `crates/nemotron/src/cuda_costs.rs` | The timing harness: fastest-of-seven over widths and a full chain (the port without the cost cache retimes once when the fresh costs drift, keeping the faster run — upstream's cached-reference shape follows the native cache tranche). |
| `families/nemotron/cuda_reuse.zig` | 75 | `crates/nemotron/src/cuda_reuse.rs` | The shared-cache state: `bytes/save/restore/drop` over the engine (the head's KV beside the target's, the NotAtMark and no-head-first refusals), the host cache's raw saved copies under its own invariant. |

Supporting: the lanes crate re-exports `LogprobRow` (lanes.zig:35) and
the row's words; the engine's `with_head` settled on its final HRTB
(the head at the engine's `'d`, the engine's own borrow free — the
snapshot flows that live past it compile); `Rounds` carries the engine
as the same documented raw bridge when its borrows cross.

Live-caught while porting: `Costs::measured`'s first port moved
`costs` before reading `verify[2]` (a plain E0382, fixed); the lanes'
`ids[k]` staging in verifyShared could not borrow the whole array
across the parts' fills (restructured as raw spans); and the cancel
adapter's borrow of the stream's check had to end explicitly before
the check moved back (the None-assigns).

Gates: Mac 313 passed / 0 failed (310 + draft_depth's and
copy_index's three tests), clippy clean on every crate touched; box
305 / 0.

## Ported (Phase 2, forty-sixth tranche — the engine)

The CUDA engine whole — upstream's `Engine`, its `Head` and its
staggered `Segments`, the heart of the family's host side (~890 lines).

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/cuda_engine.zig` | 475 | `crates/nemotron/src/cuda_engine.rs` | The engine: `init` (the context rounded to chunk keys, the NCH the captured Triton set covers or the plain count, the weights, the buffers with the shared plans, the boxed engine so the head's view keeps its address), `capture/record/captureWindows` (the serial graph with its feed, the per-row-count verify windows of the bound draw mode), `setSampling`, `newSeq/seqBytes/freeSeq`, **`bind`** (the old bound sequence keeps where it stands; the engine's seq fields take the new one's), `graphsBound`, `reset`, **`prefillFrom`** (the empty/off-grid/full-context refusals, the heat-gated chunks — segmented when set, else serial — the Keep callbacks at the grid points, the sampled token down), `beforeChunk`, `serialChunks`, `setSegments/segmentSet`, **`verify`** (the pinned meta row and ids uploaded past `copied`, the graph launch when the own sequence is bound, else the eager window), **`verifyShared`** (up to eight sequences' rows through one window — each binds, its slot uploads, its Buffers view read whole and never dropped, the eager `windowSegs`, the per-part downloads, the parity and rows set per bound), `sharedTokens/metaRow/tokens/commit/upload/written/step`. |
| `families/nemotron/cuda_mtp.zig` | 304 | `crates/nemotron/src/cuda_mtp.rs` | The MTP head: the one-allocation arena over the 24 fields in upstream's order, the pinned words with the level positions, **`level`** (0 absorbs, 1 drafts after, j>1 extends the chain; the meta advancing a word a level), **`sample`** (the stream's rule over the draft ids, or the greedy path: toF32, topk, lookup, the zeroed-fp `_keyed`), `capture/record` (levels 0/1 at every kept-row count, later levels at one row), `begin/launch` (the graphs picked by the bound mode and keep), `chain`, `confidence/drafts/draw`, **`absorb`** (a chunk's rows into the head's cache, keys and values only). |
| `families/nemotron/cuda_segments.zig` | 110 | `crates/nemotron/src/cuda_segments.rs` | The staggered prompt: `Segments` (the runner and up to three sibling scratch sets), **`prefill`** (the per-chunk ids staged and uploaded ahead of the fork, each segment's Forward reconstructed on its stream for every hook — the Hooks hold the buffer views, the walks and the stream pointers, and reach the engine through the drive's raw bridge), the last segment's hidden, logits and sampled copied back. |
| `cuda/segments.zig` (the fam side) | — | `crates/cuda/src/segments.rs` (extended) | `Fam` gained its family's error type — upstream's anytype stage passes the family's errors through; the port's trait is `Fam<E: From<Error>>` so the hooks' engine calls carry the family's Error whole. |

The port's two named unsafe shapes, each with its invariant in one
place: **`with_head`** (the head lives in a stable Box; no Head↔Engine
field pair is written through both references at once; nothing replaces
`head` while its borrow is live) and **`bound`** (the raw `*mut Seq` to
the own view or a caller's boxed sequence, the caller keeping the
address until `free_seq`). The segments' drive adds the third — the
Hooks' raw engine pointer, alive for the drive's scope. Everything
else is plain: the Forward now carries its Ops by value (Zig copies the
handle struct), the splits over the pinned words and the siblings are
free functions over the fields.

Live-caught while porting: the first `verify_shared` read its views
interleaved with the fills (the borrow checker pinned a real
aliasing — restructured into a fill pass and a parts pass); the
`end_capture` lifetime tied to the stream's borrow rather than its
driver (an engine storing graphs in itself could not compile — the
T39 signature corrected); and the segments' `known` first missed the
chunk-row min (upstream's `@min(seg[k].walk.rows, ...)`).

Gates: Mac 310 passed / 0 failed, clippy clean on the crate; box
302 / 0.

## Ported (Phase 2, forty-fifth tranche — the heat gate and the carveout's shared shape)

The Engine's two prerequisites: the thermal gate (core/heat.zig, with
its whole test suite), and the Carveout reshaped as the shared
allocator upstream's pointer graph always said it was — the piece the
Engine, its buffers and its sequences all take and give through.
**Live on the Ubuntu box: the port's `hottest()` read the machine's
own thermal zones — 54.0 C, the real hottest zone — and the
`from_env()` gate read its unset bands.**

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/core/heat.zig` | 274 | `crates/core/src/heat.rs` | The whole gate: TF_HEAT_HIGH/TF_HEAT_LOW (both or neither, low at or under high) with TF_HEAT_ROOT moving the zones; the wait loop — run at or under high, or once waiting at or under low — with its 2 s pause, its waited-seconds tally, and the stop that ends a wait as Cancelled after the pause it came in; the no-zone latch (read once, logged once); `hottest()` over `thermal_zone*/temp` in millidegrees. All five of upstream's tests mirrored: the bands' parsing and refusals, the hot-scripted wait through the REAL `wait_until` (a first draft of the port's test drove a copy of the loop — caught on read-back and rewritten), the env-var gate, the no-zone latch, the maximum-zone gather. The test's scripted reads share their script behind a RefCell, Zig's shared-mutable context made plain. |
| `cuda/carveout.zig` (the shared shape) | — | `crates/cuda/src/carveout.rs` | The Carveout's take/give run over a shared borrow now, the spans behind a RefCell: upstream's engine, its buffers and its sequences all mutate one *Carveout (a resource allocator's shared mutable state), and the port's exclusive &mut could not express that. cuda_state's Carved follows — `&Carveout` — and the host-only stub matches. The Engine's seqs and buffers now share one carveout the way upstream's do. |

Gates: Mac 310 passed / 0 failed (305 + heat's five), clippy clean on
every crate touched; box 302 / 0 (297 + the five), the live thermal
read above.

## Ported (Phase 2, forty-fourth tranche — the forward layer)

The computation keystone: Nemotron-H's forwards on CUDA, the kernel
order the Python engine's profile names. Every launch it makes — the
tf_nemo glue fifteen, the affine-4 projections, the expert plan and
kernels, scan_rows, pattn, sample's draws, argmax — was already
symbol-verified against the real fatbins (the T41 live gate); this
layer composes them in upstream's exact order.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/cuda_forward.zig` | 342 | `crates/nemotron/src/cuda_forward.rs` | The Forward whole: **`windowSegs`** (up to four sequences' rows through one shared set of scratch — each segment's own caches, conv state and meta, the double-buffered norm, the mixer indices per block kind, the head and per-segment draws), **`experts`** (route, plan, up relu^2, down; prompt takes the prefill kernels at 64 pairs a tile), **`forked`** (the decode MoE's shared halves on the side stream with the fixed precomputed plan while the routed pairs plan on the main one — fork, join, shared_wait), and the chunk path **`chunkBegin/chunkPre/chunkMixer/chunkPost/chunkFinish`** (the staggered segments' Forward hooks run these: the norm, the Mamba in-projection, conv_rows and scan_rows over the chunk, the attention's kv-write + the q copy + prefill attention, the group-rms and out-projection, the experts at prompt tiles, the last norm, p_hidden, the chunk's last row's logits and sample_last). The Marks classes (the window profile's spans), Walk (a chunk's residual delta and mixer positions), Seg/Side (a verify window's segment, the second stream with its fork and join). Upstream holds the marks and dump as mutable pointers behind a const forward — the port carries them as a RefCell and a Cell'd counter, the same interior mutability named. |

Gates: Mac 305 passed / 0 failed, clippy clean on the crate; box
297 / 0 (with the T41 symbols' launches all this composes verified
live earlier). cuda_mtp's Head reads the Engine throughout — it lands
with the engine tranche.

## Ported (Phase 2, forty-third tranche — the weight loader)

The whole GPU weight load: `cuda_weights.zig` byte for byte — the
tiled projections (qmm_fast.tile's pack_dense + transpose16 pair), the
packed expert blocks (the shared expert's halves as experts E and E+1,
the split columns staged on the host), the fp32 Mamba (the conv taps
transposed, A_log through the -exp kernel), the lesson path (a bf16
output projection quantized on the host with affine4_host, its missed
remainder kept as the rest) — plus the eager-forward dump helper.
**Live on the Ubuntu box: every kernel the loader launches —
tf_pack_dense, tf_transpose_pad16 and the experts-pack instantiation —
resolved in the real fatbins.**

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/cuda_weights.zig` | 445 | `crates/nemotron/src/cuda_weights.rs` | The loader whole: `tile` (row-stacked parts packed dense then transposed 16 — the scratch staged per part, the pack's grid from npad/64·kg·512 words), `lesson`/`rest`/`denseRest` (a bf16 `{pre}{mid}.weight` quantized on the host, scales/biases and the [n,k] rest the codes miss, columns [first, first+width) staged for the shared halves), `experts`/`packExperts` (the routed experts with the shared appended, `split` halving the shared columns on the host — `fold_shared` then `experts.make`), `mamba` (in_proj/out_proj, the conv taps as the kernel reads them, A_log widened then -exp'd on the device, gnorm raw), `attention` (q,k,v stacked through one tile, the o projection's rest), `moe` (the gate's weight and bias, the shared down's lesson becoming experts E and E+1's rest), `three` (the quantized triple, u32 words with bf16 scales and biases), and `load`/`loadMtp` (every block by its kind, the embeddings as a row table, lm_head, leftovers refused — and the MTP head: enorm/hnorm/eh_proj/the attention layer/the MoE layer, then the vocabulary head's rows for the draft ids gathered and tiled as a head of their own, the ids as i64). The port carries its own 2-d `Part` view where upstream aliases core.checkpoint.Tensor for mapped and host-made tensors alike, and a `Held` keeps a lesson's host parts under an explicit contract (the boxes never move; the loader's borrows end and start around them). |
| `families/nemotron/cuda_dump.zig` | 35 | `crates/nemotron/src/cuda_dump.rs` | The eager forward's raw dumps — each norm's h, y and xs named `{i:0>3}_*` as the oracle names them, then logits and sampled. |

Supporting: the core Checkpoint's `get`/`expect` became shared borrows
with interior used-marking — upstream's get takes no exclusivity any
reader can observe, and the loader reads several mapped tensors at
once; `Checkpoint::empty` for the MTP head's `add`-grown namespace (the
upstream `.{ .gpa, .io }` init); and `From<MissingTensor>` in the
family's Error.

Live-caught while porting: `lesson`'s missing name is upstream's `try`
— an error, not the absence of a lesson (the port first returned None,
wrong); the conv-tap fill first written wrong (caught on read-back
before it ever compiled); and the staging borrows restructured —
upstream stages through one reused host buffer, the port's calls carry
their own, the uploads byte-identical either way (the head-rows gather
split into a fill pass and a parts pass for the same reason).

Gates: Mac 305 passed / 0 failed, clippy clean on every crate this
tranche touched; box 297 / 0; the loader's launch symbols resolved
against the real fatbins.

## Ported (Phase 2, forty-second tranche — the read staging and state layers)

The checkpoint's read side, the quantize-dequantize math the loader
stages with, and the nemotron source/sampler/state layers. **Live on
the Ubuntu box: the port's hand-rolled io_uring — every layout from
the kernel's own `linux/io_uring.h` (SQE 64, CQE 16, params 120), the
x86_64 syscall numbers, the mmap offsets — submitted two reads and
completed both with the user_data tags and bytes intact** (the test
std's own IoUring carries upstream, since Rust's std has none); and
direct_io's O_DIRECT test ran against `/proc/self/exe`, the reads'
bytes equal to the buffered reference's.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/core/checkpoint.zig` (the Checkpoint half) | 57-122 | `crates/core/src/checkpoint.rs` (extended) | `get` aligned with upstream: marks the name used and refuses naming it; **`expect`** (dtype and shape checked, the log line), **`add`** (one more file — the MTP head beside the model's), **`unused`** (the loader's leftover refusal, the first five logged), and **`files`** (the paths with their mapped bytes, for the CUDA source's direct reads). The port's `open` was already the `openModel` shape; only tests called the old `get`. |
| `src/core/direct_io.zig` | 151 | `crates/core/src/direct_io.rs` | Positional reads that skip the page cache: the aligned-span read with the **short-read retry from the last 4 KiB boundary**, the pread injected as a trait exactly as upstream's fn parameter, Linux's O_DIRECT tried then fallen back, and `read_fd` — the raw-descriptor entry the source's queued reads take (upstream copies the File value; the port's File owns its close). All three tests mirrored: span/fits, the Script retry, and the Linux `/proc` byte-equality (live on the box). |
| `src/core/affine4_host.zig` | 58 | `crates/core/src/affine4_host.rs` | MLX's affine 4-bit on the host: 8 codes a u32 low-nibble-first, bf16 scale and bias (NaN keeps its bits with the quiet bit forced — glue_math's cvt.rn form differs, as upstream's two do), dequantize, and quantize (each group's minimum its bias, range over 15 its scale). The test mirrored. |
| (std.os.linux.IoUring, the piece cuda_source imports) | — | `crates/nemotron/src/uring.rs` | The ring hand-rolled: setup through the raw syscall (425), the three mmaps its params point to, SQE preparation at the submission tail, enter (426) with GETEVENTS for waits, the CQ drained under acquire/release — the layouts size-asserted against the header's own. **Live on the box: the ring test.** Off Linux a never-constructed host form stands the names in (upstream's IoUring lives in std.os.linux and the source catches its absence). |
| `families/nemotron/cuda_source.zig` | 241 | `crates/nemotron/src/cuda_source.rs` | Checkpoint reads through 64-MiB O_DIRECT slots, four in flight: page-locked on a discrete card with a copy event each (settle waits the event, not the stream), the ring when the kernel has one (a short or failed read finished by a plain read of the same span) **else each read on its own thread, reaped oldest-first by the asked order** (the port's thread body through a Send wrapper and a free fn — Rust 2021's disjoint closure captures would move the raw field, a live-caught shape). `upload` (mapped bytes queue, others flush first), `flush`, `read`, and `view` (a slot's span, valid until the next call). |
| `families/nemotron/cuda_sampler.zig` | 44 | `crates/nemotron/src/cuda_sampler.rs` | The request's rule as sample.cu reads it: margin 8, `count`, the temperature-0 `check`, the greedy head draw's Keyed, the extern Rule (size 32 asserted), and `rule`'s fills. The test mirrored. |
| `families/nemotron/cuda_state.zig` | 311 | `crates/nemotron/src/cuda_state.rs` | One sequence's device buffers: the 256-aligned Arena, the **Carved** KV pair in the display carveout (both planes or none, given back in reverse), the twelve seq fields and the thirty-five scratch fields in `scratchSizes'` own order, the shared expert's precomputed plans (`sharedPlan`'s items at 2·16 + 8·(rows-1) words, `initShared`'s halves over the routed slots), snapshot/restore/reset over the seven planes, sibling/follow for a second prompt segment. Zig's `inline for` field walks became the explicit lists in the same order; the Carveout is the cuda crate's cross-platform name. |

Supporting: safetensors' Tensor gained `rank`/`dim` (safetensors.zig:112-118),
lanes re-exports `Sampling` (lanes.zig:33), the cuda crate re-exports
`CarveoutError`, and the Carveout name exists off Linux as a
never-constructed host form (upstream's compiles only there — Zig's
laziness never analyzes it on other hosts — while the family's state
layer names the type everywhere).

Gates: Mac 305 passed / 0 failed (301 + this tranche's four portable
tests), clippy clean on every crate this tranche touched; box 297 / 0
(291 + four portable + **the two Linux-only tests live**: the
`/proc` byte-equality and the io_uring ring).

## Ported (Phase 2, forty-first tranche — the Nemotron family's foundation and launch layers)

The `tensorfold-nemotron` crate lands: the first tranche of
`zig/src/families/nemotron`'s CUDA half — the foundation (config, draft
ids, the glue's host math and references) and the launch layers (torch
ops, Triton dispatch, glue, kernels). **Live on the Ubuntu box: every
one of the 40 kernel symbols the tranche's registry names — the two
expert kernels, the two prefill experts, pack, pattn, scan_rows, the
five nemotron_ops extern-Cs, the three sample kernels, all ten torch-op
replacements, and the fifteen tf_nemo glue kernels — resolved in the
real fatbins** through `cuobjdump -symbols`, the driverless form of
upstream's "a wrong name cannot hide behind an unused path"; and
draft_ids.txt validated (49,152 ids below vocab 131,072, tiled by 64).

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/config.zig` | 344 | `crates/nemotron/src/config.rs` | The admission gate whole: the dimension reads, hybrid_override_pattern (one character a block, "M"/"E"/"*") over layers_block_type, eos int-or-array, time_step_limit, and **the quantization entries read as MLX's nn.quantize reads them** — true, a dict at the checkpoint's width, the learned bf16 projections; null and empty dicts fall to the unquantized refusal while other JSON values pass silently — every refusal reason byte-exact (both upstream tests mirrored over the Lightning fixture, the ten refusal cases naming their words). `checkShapes` pins Nemotron 3.5 Lightning 30B-A3B. |
| `families/nemotron/draft_ids.zig` + draft_ids.txt | 32 | `crates/nemotron/src/draft_ids.rs` + the file beside it | Whitespace-separated ids each below vocab, a multiple of 64 (DraftIdPastVocabulary, DraftIdsNotTiled); the file embedded with `include_str!` where upstream's build generates a module. Upstream's test mirrored (the 64-id `{d:>2} ` grid). |
| `families/nemotron/glue_math.zig` | 121 | `crates/nemotron/src/glue_math.rs` | The glue kernels' scalar math op for op: fma, bf16 round-trips (cvt.rn, NaN to 0x7fff), and the **within-one-ulp exp and log1pUnit** — the j·ln2 split, the degree-7 and atanh polynomials with every constant the nearest f32 (Zig's hex floats spelled as their exact shortest round-trips) — plus sigmoid/silu/softplus over them. All three tests mirrored, the ulp harness frexp/ldexp hand-written. |
| `families/nemotron/glue_ref.zig` | 418 | `crates/nemotron/src/glue_ref.rs` | Host references for every glue kernel, bit-exact: the thread-shaped reductions (butterfly, sumSquares at 256/128 threads, warp order), scaleStore's group sums, embed's MLX 4-bit rows, the norms (add/moe/concat/group), the router's slice fma chains, top-k by score-plus-bias with lowest-id ties, the conv's fma taps through SiLU twice-rounded, the scan's state replay (softplus-dt clamp, 2·4·8 lane structure, exp(a·dt)), **the attention's online-softmax chunk/tile structure** (α-rescaling, the 16-lane butterfly denominator), and keyed_greedy's f64 rank with the share's sum. Both tests mirrored (the one-key attention, the top-k tie). |
| `families/nemotron/cuda_prompt_grid.zig` | 28 | `crates/nemotron/src/cuda_prompt_grid.rs` | end/resumable — the zero-anchored grid; upstream's test mirrored. |
| `families/nemotron/cuda_torch_ops.zig` | 151 | `crates/nemotron/src/cuda_torch_ops.rs` | The torch-op replacement launches: argmax (bf16, NaN first), toF32, **topk's four 8-bit digit passes then ordered compaction** with its workspace arithmetic, lookup, strided copies, mambaA — the development launchers' geometry; upstream's workspace test mirrored. |
| `families/nemotron/cuda_triton.zig` | 119 | `crates/nemotron/src/cuda_triton.rs` | The captured Triton set's launches, each with the Python wrapper's grid and constexprs: the thirteen wrappers (embed, the norms, route/topk, conv/scan/group-rms, kv-write, the 512-key chunk/merge pair, concat, **keyed with its splitmix/pcg constants**), the Shape/Attn/Keyed types at module scope, and `divisor`. Upstream's slices test mirrored. |
| `families/nemotron/cuda_glue.zig` | 243 | `crates/nemotron/src/cuda_glue.rs` | Every glue launch on one stream, ours or the captured set's (the `tri()` dispatch per call): the fifteen tf_nemo kernels with their grids, shared-memory stages (the router's 16×16 slice padded a word) and shape refusals (RowTooWide, RouterTooWide, ScanShape, AttentionShape, KeyedRule); chunk_keys 512 / chunk_blocks 64; upstream's router-shape test mirrored. |
| `families/nemotron/cuda_kernels.zig` | 296 | `crates/nemotron/src/cuda_kernels.rs` | The registry: the 21-module image list in upstream's exact order, every symbol resolution (the mangled instantiations and the extern-C names), the shared opt-ins (38400 prefill experts, 65536 pattn), the SM counts into expert_blocks, GB10/integrated detection, the Triton set's load, and `Ops` — all the launch helpers (draw/logprob with the ids-optional pair, the affine-4 delegations, restRows, the routed plan with its bounds, experts/prefill experts, pattn, scan_rows, the copy/fill/upload/download stream ops, serialFeed); upstream's items test mirrored. |

The crate's one `Error` enum carries the family's error names (the
config refusals, the draft-id tiles, the shape refusals) with the CUDA
runtime's inside — Zig's anyerror has no boundary. Note for the record:
upstream's `float` helper (config.zig:117) is uncalled there too; the
port keeps it for the later tranches, allowed dead. Gates: Mac 301
passed / 0 failed (288 + this tranche's 13), clippy clean; box 291 / 0;
golden 2/2 and E2E green in the workspace run.

## Ported (Phase 2, fortieth tranche — the fatbin build pipeline)

`zig/build/cuda.zig`'s kernel pipeline onto cargo, and `kernels.rs` flipped
from its host-only shape to the embedded images. The `kernels/cuda` sources
themselves are copied into the tree byte-identical (39 files, like the
metal tree before them). **Live on the Ubuntu box: all 24 fatbins built
through nvcc 13.3** (torch's own flags, each extension's `extra_cuda_cflags`,
`-gencode` for sm 121), and **every mangled name the port's symbol tables
claim resolved in the real fatbins** — gdn's 2 replay + 8 tree kernels,
qmm_group's tile-2, qmm_prefill's prompt GEMM, lane_gemv and its split,
experts' 4 plan kernels, fp8_lane's 8 qmmf instances — through
`cuobjdump -symbols`, the driverless form of upstream's runtime resolution
test (runtime_tests.zig:419, which needs a GPU). The prebuilt path embedded
the same 24 real fatbins; the missing-file refusal says upstream's own
"missing or empty CUDA fatbin"; an unknown `TENSORFOLD_SM` surfaces nvcc's
own fatal text per kernel.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `zig/build/cuda.zig` (the fatbin pipeline) | ~110 of 229 | `crates/cuda/build.rs` | The `kernels` table whole — all 24 entries with the flags their Python extension passes (torch_ops: no contraction, no flush to zero; the nemotron glue: IEEE div/sqrt for bit-for-bit host references; gdn's/prefill_attention's/scan_rows' `--fmad=false`) — `torch_flags` verbatim (torch 2.13's cpp_extension set incl. `--expt-relaxed-constexpr`, `-std=c++20`), and `fatbin()`'s exact command: `nvcc -fatbin <torch flags> <kernel flags> -gencode=arch=compute_<sm><a>,code=sm_<sm><a> per target -MD -MF <dep> -o <out> <src>`, the 24 compiles in parallel. `TENSORFOLD_NVCC`/`TENSORFOLD_FATBINS`/`TENSORFOLD_SM` mirror `-Dnvcc`/`-Dfatbins`/`-Dsm` (default 121); neither of the first two builds host-only. The nvcc version text is an input of every fatbin (cuda.zig:90), so it rides each kernel's stamp; the depfile's headers feed the stamp the way upstream's build consumes it; the source tree is watched coarsely and each kernel's stamp decides whether nvcc runs — Zig's per-step laziness inside cargo's one script. `checkDistFatbins`'s missing-or-empty refusal guards the prebuilt set, every file copied into OUT_DIR for `include_bytes!`. |
| `zig/src/cuda/kernels.zig` (the flip) | 71 | `crates/cuda/src/kernels.rs` | `available` is `cfg!(kernels)` — the build's `with_kernels` — and each image is an aligned `Fatbin`: upstream embeds at `align(16)` and `Module::load` reads the image at its alignment, while `include_bytes!` guarantees none, so each blob sits in a `#[repr(align(16))]` wrapper (its generic field building as the sized `[u8; N]` and the reference unsizing to the slice tail) and the callers pass `&image.bytes`. Host-only keeps every image empty and the module's logic — the gdn symbol tables, the 8 spelled-out tree instantiations, `treeVariant`'s dispatch — unchanged from the thirty-ninth tranche. |

The one consumer so far (fp8's `Lane::load`) now passes
`&kernels::fp8_lane.bytes`; the host-only refusal before `Module::load`
stays. The box's two Linux-only unused imports in `carveout.rs` (invisible
on macOS, where the cfg'd modules don't compile) are gone. Gates: Mac 288
passed / 0 failed, clippy clean on this tranche's files; box 278 / 0
host-only and 28 / 0 with the real fatbins embedded; golden 2/2 and E2E
green.

## Ported (Phase 2, thirty-ninth tranche — the CUDA segments, quantized projections and runtime libraries)

The staggered-prompt core and the five CUDA modules behind it, plus cuBLASLt
and NCCL — the last of `zig/src/cuda` except the fatbin build pipeline and
the family CUDA halves. All pure-logic tests run green on both platforms;
**cuBLASLt's whole 15-symbol table resolved live on the Ubuntu box** against
the real `libcublasLt.so.13` (CUDA 13.6.0.2, `cublasLtGetVersion` answering
130600); NCCL is not installed there, so its `open()` refusal is the
verified outcome — exactly upstream's host behavior. A live-caught port
bug: fp8's `shared_bytes` wrote `4 * max(stage, partials)` where upstream
has `@max(4 * stage, partials)` — upstream's own test values (50176 for a
64-row tile) caught it before anything shipped.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/core/stagger.zig` | 180 | `crates/lanes/src/stagger.rs` | The backend-neutral stagger whole: `rows`/`start` (near-equal, first ones longer), `next` (the fewest calls of two segments of up to `step`, each `min_rows` or more), `chunked`/`chunkRows` (whole serial chunks cut exactly where serial chunks fall), and `drive` — the hook order itself (begins; per layer, per segment in row order: pre, mixer, post, with k waiting on k-1's post-mixer signal ahead of pre or of the mixer). `drive` runs over a `Hooks` trait (Zig's `anytype`). Upstream's three tests mirrored whole, the third (the queue simulation that checks every dependency holds and nothing deadlocks) through the port's own driver of the same queues. |
| `src/cuda/segments.zig` | 323 | `crates/cuda/src/segments.rs` | Staggered prompt segments on CUDA streams: the `Runner` (side streams, handoff/join/fork events made once and reused — the port's `Stream` owns its CUDA object, so `Lane` borrows it), `Ops` and `Fam` as traits (Zig's `anytype` pair), and `stage` — fork, drive, join, with the error path joining what was queued and draining every lane before buffers are reused. **`handoff[k]` is segment k's mixer event (waited by k+1), one event a pair serving every layer.** Both simulation tests mirrored: the stream simulator (a record marks its stream's position, a wait takes the event's latest record — the port's xorshift picks the orders, the contract holds for every one) proving two calls with reused events never deadlock and every dependency in `Check` holds over 200 seeds × 4 widths, and the missing-handoff test proving the check bites. The port was written against the full upstream text after a first draft guessed the adapter shape — the rewrite follows the source line by line. |
| `src/cuda/kernels.zig` | 71 | `crates/cuda/src/kernels.rs` | Host-only shape: `available = false`, every fatbin image empty — exactly upstream's no-nvcc build, which the fatbin-pipeline tranche flips to the embedded images. The gdn symbol tables (replay pair, the 8 tree_kernel instantiations spelled out from upstream's comptime `tree`) and `treeVariant`'s GPU dispatch (wide = streams ≥ 2 on 12.0 with ≥ 96 SMs) as array selection. |
| `src/cuda/fp8.zig` | 224 | `crates/cuda/src/fp8.rs` | Block-FP8 projections on fp8_lane.cu: `sharedBytes`/`splitK`/`bucket`/`padded` pure and tested against upstream's own values, `kin` + `packCodes`/`packScales` (the kernel's fragment order, rows past n zero/one — both permutation tests mirrored), the `Plan` chooser (fused/cluster/reduce as qmmf_cuda picks), and `Lane` — the 8 instances by exact mangled symbol, the row-tile shared opt-ins, `partBytes`, and `matmul`'s launch shape (the z-dim the slice count when not fused, the cluster of `sk` when clustering, the reduce kernel after). `load` refuses `BuiltWithoutKernels` in host-only builds. |
| `src/cuda/qlinear.zig` | 256 | `crates/cuda/src/qlinear.rs` | Quantized projections behind one call: the `Weight` view per format (affine-4 or fp8g) with `Linear` dispatching decode/prompt rows per format — a format that is not loaded refused before any launch (the port's test stub standing in for Zig's `undefined` stream); the affine-4 kernels: `splitK` by shape alone (upstream's Python-shape test values), the split-K partials/tickets buffers, `gemvSplit`/`gemv`/`cluster`/`prompt` with their exact `Args` orders (the `Part`/`Parts`/`GemvPart` extern structs size-asserted 56/232/48) and launch shapes (the cluster's `sk` CTAs, the prefill's 12-MiB band). |
| `src/cuda/grouped.zig` | 77 | `crates/cuda/src/grouped.rs` | experts.route's plan on experts.cu: `maxItems` (an item a used expert plus one a `tile` pairs past its first — upstream's capacity test), the four plan kernels by exact mangled symbol, and `route` — the one-block plan under 1024 pairs, else rank (blocks of 1024) → offsets → scatter, each launch's `Args` in upstream's order. |
| `src/cuda/cublaslt.zig` | 163 | `crates/cuda/src/cublaslt.rs` | cuBLASLt dlopen'd with **its own error set and API table**, fields by exact symbol: the row-major bf16 product as a column-major view (D^T = W·X^T, transa=t/transb=n, fp32 compute only), the descriptor/layout/preference chain built and unwound exactly (the port's `unwind` the errdefer chain, Drop the same), the heuristic's first algorithm picked once with the workspace bound, `Algo`/`Heuristic` size-asserted 64/96, and `run`'s `Invalid` when the workspace falls short. **Live on the box: all 15 symbols resolve against the real 13.6 library, the version call answering 130600.** |
| `src/cuda/nccl.zig` | 71 | `crates/cuda/src/nccl.rs` | NCCL dlopen'd for tensor-parallel ranks, the same shape: its own error set, the 11 collectives/communicators by exact symbol, `UniqueId` (128 bytes asserted), and the version call. Not installed on the box — the `LibraryUnavailable` path verified there, upstream's host behavior on a machine without NCCL. |

Driver `Error` gains the upstream error names this layer raises (`Segments`,
`BuiltWithoutKernels`, `FormatNotLoaded`, `RowStride`, `WindowTooWide`,
`SplitTooWide`). Note for the record: the Mac's clippy moved to 1.96 between
tranches and its new lints (`items_after_test_module`, bool `assert_eq!`,
needless-range) now flag a handful of pre-existing lines in older tranches'
files — this tranche's own files are clean; the sweep of the older hits is
its own follow-up.

## Ported (Phase 2, thirty-eighth tranche — the CUDA Triton, aot and carveout layers)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/cuda/triton.zig` | 93 | `crates/cuda/src/triton.rs` | Triton kernels ahead of time: the Meta (Triton's own field spellings, the unknown ignored — parsed and tested), the Kernel load (the >48-KiB dynamic-shared opt-in the Triton launcher does: the device's opt-in limit read, the cache config preferred shared, the static shared subtracted), the launch geometry (x times num_ctas, 32 × num_warps threads, the cluster and its spread when num_ctas ≠ 1), `launch_on`'s validations (the divisible-16 args, the scratch the metadata demands, the non-portable cluster size at num_ctas 16), and the global-scratch arithmetic. The launch-geometry test caught its own bug: the test's Meta never set `global_scratch_size` (the port's test, fixed by setting it — the geometry itself was right). |
| `src/cuda/aot.zig` | 210 | `crates/cuda/src/aot.rs` | The captured-set layer whole: `pick` (explicit or the binary's `share/tensorfold/cuda/sm<cap>` with aot.json), the aot.json shapes (the kernel's fn/hash/name/num_warps/num_ctas/shared/pdl/params/consts — serde with the defaults Triton's exporter leaves out), and **the specialization rules** — the meat, all pure and tested: a pointer's 16-divisibility must match what the capture recorded, an int Triton folded only ever the value 1, the type names Triton's own (`*bf16`, `fp32`), the constexprs equal by int and by bits, the runtime count exactly the params. Plus `find`'s diagnostic log (every argument printed the way upstream prints it), `smallest_const` (the smallest at or above the floor — tested over variants), and `run`'s packing in the variant's own param order. Four tests over every rule. |
| `src/cuda/carveout.zig` | 232 | `crates/cuda/src/carveout.rs` | GB10's display memory as device memory: the pure placement whole and portable — `round_bytes` (whole framebuffer rows), `requested` (the flag/`on`/`mib` option rule with the row-floor error), and **`Spans`** (first-fit 256-byte-aligned placement, the given-back room retaken) with **upstream's own five tests** green on both platforms; the DRM dumb-buffer shapes and ioctls (drm_mode.h's constants and layouts asserted where compiled — Linux; a live-caught **visibility bug** on the box: the extern fns private to the `drm` module, the glob import resolving nothing, the error pinning it). The `Carveout` itself (open/register-DEVICEMAP-first/map/take/give, the close in reverse) is Linux-only and compiles against the box's glibc. |

## Ported (Phase 2, thirty-seventh tranche — the CUDA module, launch and graph layers)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/cuda/module.zig` | 83 | `crates/cuda/src/module.rs` | Loaded GPU code: the cubin/fatbin image (its 8-byte alignment and the empty-image refusal — upstream's own "built without kernels" line), PTX through `cuModuleLoadDataEx` with the JIT error log wired into the caller's buffer, the kernel by its exact symbol (the not-in-module log), the device globals, and the Function's attributes/occupancy/48-KiB dynamic-shared opt-in. Unload on Drop. |
| `src/cuda/launch.zig` | 143 | `crates/cuda/src/launch.rs` | The argument packing whole: `Args` — up to 48 values in 2048 bytes at their **C alignments**, the pointer array rebuilt on each `pointers()` (a moved Args never handing out stale addresses), `integer`'s 4/8-byte reads; `Config` (every dimension non-zero, a block at most 1024 threads) and `launch` — the plain path through `cuLaunchKernel`, the extended through `cuLaunchKernelEx` with the attributes in the ABI's order (PDL, cooperative, the cluster dimension, the spread preference). Upstream's own test ported: the offsets [0, 8, 12, 16, 24] with the values read back through the packed pointers — green on both platforms. |
| `src/cuda/graph.zig` | 136 | `crates/cuda/src/graph.rs` | The whole graph surface: capture (begin/end/status on a stream), the node-by-node `Graph` (addKernel/setKernel/depend/nodeCount/nodes/instantiate), `Exec` (upload, launch, the in-place kernel update, the topology-preserving `update` with the driver's verdict through `ExecUpdateResultInfo`), and `nodeParams`' plain-config refusal (cluster/PDL/cooperative are launch-only, never graph nodes). |

## Ported (Phase 2, thirty-sixth tranche — the CUDA driver layer)

The `tensorfold-cuda` crate lands (the port of `zig/src/cuda`'s driver
half), **compile- and load-verified live on the Ubuntu box**: the stub
`libcuda.so.1` resolved all 70+ entry points by name, its `cuInit`
answered with a real CUDA error code through the mapped error path, and
**every upstream kernel source compiled** — all 18 `.cu` files to PTX
for sm_90 on CUDA 13.3.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/cuda/abi.zig` | 222 | `crates/cuda/src/abi.rs` | The ABI table whole: the types, the result codes, the attribute constants, the launch structs — and `Api`, every entry point declared with its exact exported symbol. Upstream's comptime field loop is a declarative macro: one table declares the struct and the resolver, a missing symbol refusing the whole driver. The comptime size assertions port as a test (LaunchAttribute 72 / value at 8, LaunchConfig 56, KernelNodeParams 72, ExecUpdateResultInfo 24) — green on both platforms. |
| `src/cuda/driver.zig` | 84 | `crates/cuda/src/driver.rs` | The dlopen'd driver: the platform's own `dlopen`/`dlsym` (upstream's std.DynLib — the port's hand-rolled convention), RTLD_NOW, every symbol resolved, `cuInit` at the end; the checked calls with the driver's own error name and text — NOT_READY a state, code 2 the out-of-memory, the rest the generic failure. The loader test runs on both platforms: macOS's absent library the `DriverUnavailable` path; the box's stub the resolution plus the live `cuInit` refusal (code 34, the stub's own) through `CudaFailed` — an outcome other than `MissingSymbol` is the contract holding. |
| `src/cuda/context.zig` | 65 | `crates/cuda/src/context.rs` | One device's primary context, retained, made current; the capability read, the name, the memory info. |
| `src/cuda/stream.zig` | 79 | `crates/cuda/src/stream.rs` | Streams (non-blocking their flag) and events (timing or not): ordering, waits, `done`'s NOT_READY-is-not-done, the elapsed milliseconds. |
| `src/cuda/memory.zig` | 253 | `crates/cuda/src/memory.rs` | Device memory and pinned host memory, each owned by one value: the usage counters (device, host, the peak since the last reset) with their lock, the borrowed span, the span arithmetic, the blocking copies (upload's own sync) and the async ones, the byte and word fills. Upstream's three tests ported whole — the counts and the peak, the borrowed span's free leaving everything alone (its `undefined` driver made safe through a None-entry-point stub), and the peak reset's read-store pair proven atomic against a concurrent allocation (the hook's port). The **first test-caught port bug** in this crate: the tests share global counters and run in parallel — the guard upstream's serial test runner never needed. |
| `kernels/cuda/*.cu` (18 files) | 3630 | not ported — CUDA C, shipped to the box | **All 18 compile**: `nvcc -arch=sm_90 --expt-relaxed-constexpr -ptx` green on CUDA 13.3 — a live catch confirming the flag: `gdn.cu` fails without `--expt-relaxed-constexpr` (a constexpr host call from a global), and upstream's own `build/cuda.zig:47` passes exactly that flag. The fatbin pipeline (build.zig's `-code=compute_90,sm_90` fatbins) is the next tranche beside the module/launch/graph layers. |

## Ported (Phase 2, thirty-fifth tranche — the port on Linux, toward CUDA)

The port now **builds and fully tests on Linux** (the Ubuntu box at
192.168.1.55 — CUDA 13.3 toolchain, 32 cores; the working directory
`/home/ubuntu/development/tensorfoldrust`, the upstream sources at
`…/tensorfold-zig`), the prerequisite for the CUDA crate the toolchain
verifies. 20 suites / 247 passed / 0 failed there, all gates green on the
Mac after the same tree.

| The work | Upstream | Rust | Notes |
|---|---|---|---|
| The compile-time family selection | `native.backends` is target-selected (metal.zig's path on macOS, the CUDA hosts on Linux) | `crates/metal` + `crates/qwen35` empty crates off macOS (`#![cfg]`), their deps target-conditional, the Metal serve tail and the family's integration tests gated | A Linux build's `serve` refuses a `qwen3_5` checkpoint with **exactly upstream's own message** ("the native engine has no backend for … the Python engine 0.6.6 may serve them"), verified live on the box. |
| The Linux FFI shapes | `learned_disk.zig:5` (linux's counts 64-bit, a 24-byte tail; the sizes upstream's test asserts) | `learned_disk.rs`'s `Stat` cfg'd per platform | Upstream's own `@sizeOf(Stat)` assertion ported: 112 on linux, 64 elsewhere — green on both. |
| The Linux RAM read | `std.process.totalSystemMemory`'s read there | `cache_fit.rs`'s `ram()` reads `/proc/meminfo`'s `MemTotal` on Linux | The prompt-cache budget plan works on the box; `footprint` stays macOS-only exactly as upstream (null elsewhere). |
| **The live-caught O-flag bug** | auth.zig:65's `.NOFOLLOW` | the key file's open flags cfg'd **from each platform's own fcntl.h** | Caught twice over on the box: macOS's `0x400000` is O_DIRECTORY on Linux, and a mis-remembered "O_NONBLOCK" `0x4000` there is **O_DIRECT**, breaking small unaligned reads with EINVAL — the tests pinned it, the box's headers settled it (`__O_NOFOLLOW 0400000` = 0x20000, `O_NONBLOCK 04000` = 0x800). |
| The next tranche's ground | `src/cuda/` (~2.8K) + `kernels/cuda/*.cu` (~3.6K) | — | The CUDA 13.3 toolchain on the box (nvcc + NVRTC + the libcuda **stub** — compile-verified, no GPU) is the target for the `tensorfold-cuda` crate; the upstream sources shipped to the box for the kernel-ABI work. |

## Ported (Phase 2, thirty-fourth tranche — the single-stream download whole)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cli/pull_file.zig` | 152 | `pull.rs`'s `download_one` + `link_into_snapshot` | The single-stream download at full fidelity, replacing the port's simplified baseline: **the range resume** — the LFS files download into a `.incomplete` beside the blob, a restart sending `Range: bytes=N-` with **the on-disk prefix read back and fed into the same streaming sha256** (the check spanning the whole file, nothing allocated whole), a hub that answers a range with the whole file restarting from zero; **the git blob sha1** for the small files (`sha1("blob SIZE\0" + bytes)` against the tree's oid — the port had checked nothing for them, a fidelity catch); the size check; the rename into blobs with the `MiB` line upstream prints. And `linkIntoSnapshot` fixed to the upstream shape: **the relative `../../blobs/NAME` symlink** (the port had linked to absolute paths — the cache is movable upstream) and the **traversal refusal** (`snapshotPathOk` — the port had linked a hostile tree path anywhere; a security catch). Seven tests over a local HTTP server: the whole download verified and renamed, the interrupted prefix resuming with exactly one ranged request, the rangeless restart, the git sha1 pass and refuse, the short-body size refusal, upstream's path table, and the relative link's read-back. |

## Ported (Phase 2, thirty-third tranche — the 16-way piecewise download)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cli/pull_parts.zig` | 182 | `crates/cli/src/pull_parts.rs` | The ranged 16-way whole: files at least 64 MiB as 32-MiB pieces on one shared queue over up to 16 connections — each piece resuming within itself after a reset or stall (five attempts, the fetch `done` offset), its marker going down only once every byte is written, a restart skipping the marked pieces; a 206's `Content-Range` first byte verified against the ask (the hub answering a range with the whole file `RangeUnsupported`, the caller's single-stream fallback); the post-assembly sha256 digest. Tested over a **local range server** (a test-spawned HTTP listener over an in-memory file, its requests recorded): the pieces assemble byte-identical, the markers clean, one request a piece; a restart with a marker standing fetches only the missing pieces (the requests counted); the rangeless hub refuses; `discard` restarts a file; a short file refuses its digest. Upstream's own piece table asserted. |
| `cli/pull.zig:100-155 fetchBig` | 60 | `pull.rs`'s `fetch_big` | The caller wired: the large LFS entries collected with their staging files (`.ranges` beside the blob), the ranged fetch, the `RangeUnsupported` fallback to one stream a file, **each file's sha256 verified before it becomes a blob** — a mismatch discarding and fetching the file once more, a second mismatch refused ("the bytes do not match the hub's sha256 twice"), the whole staged file renamed into blobs, the "MiB in N pieces" line. With it: `download_retrying`, the single-stream path gaining upstream's retry shape (pull_file.zig:26 — five attempts, the wait doubling from 250 ms, a sha mismatch restarting once). The single-stream **mid-file range resume** (pull_file.zig's `.partial` + the on-disk prefix feeding the same digest) remains the named next piece. |

## Ported (Phase 2, thirty-second tranche — the key gate and the reply counter)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/server/auth.zig` | 380 | `crates/server/src/auth.rs` | The digest store whole: every key SHA-256'd, the matches timing-safe; the sources — `--api-key` (labels `cli-N`), `TENSORFOLD_API_KEY` comma-split (labels `env-N`, **always merged** — the port had read it only when no flag key stood), and the key file (`label: key` named lines with the label rules, bare lines `file-N`, comments skipped, ≤1 MiB, UTF-8, **a regular file others cannot read** — the chmod-600 refusal — opened NOFOLLOW); the file **reread at most once a second when its stat stamp changes or SIGHUP asked**, a refused reload closing the file's keys while the static ones stand, a request's label outliving the reload. Upstream's four auth tests ported whole (the gates/digests table, the init refusals, the file's refusal/read/reread, the label's outliving). |
| `server.zig:249 authenticate` + `:257 countReply` | 40 | `routes.rs`'s `auth_and_count` middleware | The dispatch-level gate the per-handler checks became: OPTIONS passes (the CORS preflight), the exact `gated()` path set (the `/metrics` exception under `--metrics-open`, the `endsWith` tails), the 401 — the corpus's own body (`param: null`, `code: invalid_api_key`, the `WWW-Authenticate: Bearer` header, the connection closed) and the Messages paths Anthropic's own shape — and **every reply counted** under its key's label or `unauthenticated` (the `requests_total` family, never wired before this tranche). The per-handler auth checks swept away (20 sites), the handlers back to their own business. |
| `auth.zig:16 installHangup` | 6 | the serve's SIGHUP handler | SIGHUP flags the store's reread (the handler only sets the atomic — async-signal-safe). |

## Ported (Phase 2, thirty-first tranche — the client-disconnect cancellation)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `chat.zig:423 Generation.cancel` + the gone checks | ~30 | `chat.rs`'s bridge shell + the routes | A streaming client that leaves mid-reply cancels the engine's request: the SSE consumer's drop closes the bridge's chunk channel, and the bridge's failing send — upstream's sink-emit failure — cancels the request, waits for the engine's own end, and counts the disconnection when the engine reports the cancellation (`chat.zig:426`'s `disconnected` on `.cancelled` with no own reason). The **request ids made unique** first: the port had hardcoded id 1 for every submit, so concurrent streams collided in the cancel queue — a latent bug the tranche caught — now a per-server counter keys each. Wired on all four streaming surfaces (chat, Messages, Responses, completions). The E2E probes the corpus's cancel case live: a socket leaves mid-reply, `client_disconnections_total` counts it, and a fresh request answers (the lane freed). |

## Ported (Phase 2, thirtieth tranche — the parse errors and the dispatch tail)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/server/json_parse.zig` | 336 | `crates/server/src/json_parse.rs` | ``json.loads`` on the request bytes with CPython's own decoder and scanner wordings: the BOM dropped (or refused for already-decoded text), the UTF-8 codec errors (``'utf-8' codec can't decode byte 0x… in position N``, the continuation and end-of-data cases), every scanner failure in Python's ``msg: line L column C (char N)`` format — Expecting value, the property-name and ':'/',' delimiters, the Illegal trailing comma, Extra data, Unterminated string, the control characters, the \escape and \uXXXX forms, the 4300-digit limit, the 900-deep recursion answer — and **``-0`` canonicalized to the int ``0``** (the number-edge gap's first half closed). The values land in serde_json: ints past its widths fall to f64 and the NaN/Infinity literals read as null (the remaining named gap — nothing pins them). The corpus's pinned messages byte-verified against the running Zig server through the golden harness. |
| `openai.zig:120` the chat/completions body read | — | `chat.rs`'s `chat_completions` + `completions.rs` | The routes read raw bytes through the new parser — the port's **extractor gap closed** for both surfaces: a malformed body answers Python's own message (the bare Other-kind body, exactly the corpus's `{"error": {"message": …}}`), a non-object body Python's AttributeError (`fields::require_object`: ``'list'/'NoneType'/'str' object has no attribute 'get'``, upstream fields.zig:26's kind and wording), a missing or empty messages the normalize's own **non-empty** wording (the port's `prepare` had short-circuited it with a divergent "must be a list" — a word-for-word catch). |
| `auth.zig:248 routePath` + routes.zig's dispatch tail | 12 | `routes.rs`'s fallback | The odd paths the status group pins: the query stripped and trailing slashes trimmed — an empty route and `/health` the health route, **any** route ending in `/models` the models one (`/x/models` serves!), `/v1/health` the unknown path. Router tests over every shape. |
| `status_routes.zig:26` the health reset | 2 | `routes.rs`'s health | `?reset_peak=1` resets the engine's peak before the counters read. |

## Ported (Phase 2, twenty-ninth tranche — the legacy completions)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `openai.zig`'s `is_chat=false` half | ~150 | `crates/server/src/completions.rs` + `chat.rs`'s `prepare_completion` | The whole legacy surface: the plan (`legacyPrompt` — token ids as given with the vocabulary's own range refusal, bools reaching the ids branch and refusing on the value; anything else `promptText`: a string itself, null empty, an all-int list decoded, a nested list joined on newlines, anything else Python's text), messages riding the template when a non-empty array came, a prompt's ids the plain encode **with the specials** (prompt.zig:81) or as given, thinking off for a prompt (chat.zig:161), no tools (openai.zig:127 reads them for chat alone), logprobs refused (the model's own refusal first on Metal — the completions-only wording behind an engine that reports rows). The shared tail extracted (`finish_prepare`: the window refusals and clamp, the budget, the call gate, the structure, the sampling, the stops, the request build) — the chat plan and the completion plan one tail, upstream's one prepare. The whole reply `wholeBody`'s else branch (`text_completion`, the choice's `text`, `logprobs: null`, the `cmpl-` id) with the same extras; the stream the bridge's completion shape (`chunk_body`'s `is_chat`: the prose in `text`, the role chunk never opening) and the context refusal inside the stream. |
| `openai.zig:523-533` the usage chunk | 11 | `chat.rs`'s bridge | `stream_options.include_usage`: the usage a chunk of its own — empty choices after the last — for the completion **and the chat** stream (the port's chat path had always inlined it; upstream's one mechanism serves both routes, the corpus's usage-chunk case pins the shape). |
| `prompt_cache_test.zig`-style live parity | — | `golden.rs` | The golden harness grew a completions leg: both servers, the same greedy text and prompt-token count — the raw prompt's reply (the think markers passing through as text, the completions' own behavior) byte-equal through the real engine. The E2E battery probes the corpus's cases live: the text/ids/number/nested/messages shapes, the empty-prompt and range refusals, the streamed chunks, the usage chunk on both surfaces. |

## Ported (Phase 2, twenty-eighth tranche — the Store-side learn flow)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/prompt_learn.zig` | 146 | `crates/lanes/src/prompt_learn.rs` | The learn flow whole, single-rank: the pending cleanup first (an unchecked cleanup refuses, upstream's UncheckedLearnedCleanup), the payload arithmetic (the state's bytes, the 256-byte and token/start allowances, the index's scratch beside), the disk shortfall, the victim plan across this identity's metas (their reclaims, the `1<<63` recency offset that sweeps the other identities first) and the others' trees, the deletions, the reserve, the journal, the family's write, the index, the journal cleared — every refusal the bounded backoff's. The peer half (`peer_need`/`peer_reserve`/`peer_finish`, the paired vtable's ACK failures) is the fabric tranche's; the flow's shape leaves its seams. |
| `prompt_cache.zig`'s learned slots + `recall` | ~110 | `prompt_cache.rs` | The `Snapshots` learned slots — `write`/`read`/`forget`/`forget_checked`/`reclaim`, each an optional the null vtable entry is, with the presence probes the null checks are — and the single-rank helpers (`single_reclaim`/`single_forget_checked`, the `{key}.bin` file). The Store's `imprint` (owned where upstream borrows the host's, `imprint`/`imprint_mut` the observation); `keep`'s learn calls on both shared paths, the cut's `starts` carried; and `recall` in the lookup — a learned state longer than memory's read back as a shared entry, the span-carrying requests refused it, the unreadable one unlearned and forgotten, the touch after the read. |
| `core/prompt_cache_fake.zig` | 208 | `crates/lanes/src/prompt_cache_fake.rs` | The shared test family, extracted from the store's tests and grown its learned half: the state file `{key}.bin`, the counted writes and forgets, the failed write and failed checked deletion, the learned flag riding where upstream's vtable choice does — the pass reset keeping it (upstream's reset list, prompt_cache_fake.zig:181). |
| `learned_fault_test.zig` | 241 | `prompt_learn.rs`'s tests | Five of the eight, assertion for assertion: the null clock (no eviction, no half of a write), the other-identity cap pressure planned before the write (the sweep), the missing indexed half (its reclaim cannot promise, the valid victim survives), the failed rollback deletion surviving the restart (the journal stands, the recovery before the cap admission — the failures driven through the family's own write and checked deletion, upstream's peer write aside), and the eight torn `used` stamps (the store learns over each). The peer-ACK case is the fabric tranche's; the unlink and admission cases already ride their own modules' tests. |
| `prompt_cache_test.zig:290/:320` | 85 | `prompt_cache.rs`'s tests | The two end-to-end cases: a learned harness state outlives its store — a fresh session on a **new** store resumes it from disk, the pass equal to a fresh one (`from 5` through the recall); and past the cap the least recently used goes, its file with it, while a file lost behind the store's back unlearns its state — the next pass learning it again. |

## Ported (Phase 2, twenty-seventh tranche — the learned-disk machinery)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/lanes/learned_dirs.zig` | 123 | `crates/lanes/src/learned_dirs.rs` | The bounded-name identity directories: `next` in id order (a malformed tree an error, not a skip), the acknowledged `unlink` (a directory refuses, an absent file fine), `bytes` (a non-file in the tree a type error), `fileBytes`, `otherBytes`/`totalOthers`/`total`, the `used` recency hint (a torn read oldest, an I/O error refused), `removeOther`. Upstream's unlink test ported. |
| `core/lanes/learned_disk.zig` | 126 | `crates/lanes/src/learned_disk.rs` | `available` — the port's own `statvfs` extern with the darwin struct shape (the rusage lesson: the layout tested against a real read) — and the `Admission`: the free-disk floor, the in-flight reservation, the bounded backoff (failures doubling to a 60-second ceiling, a grown free space cutting through), the clock and free reads injectable exactly as upstream's test seams. Upstream's floor/overflow/unknown-space/backoff test ported case for case, and the fails-closed real-statvfs test. |
| `core/learned_plan.zig` | 45 | `crates/lanes/src/learned_plan.rs` | The victim planner: one LRU set that must satisfy both disk floors and the cap together — an impossible shortfall deletes nothing. Upstream's test ported case for case. |
| `core/prompt_imprint.zig` | 392 | `crates/lanes/src/prompt_imprint.rs` | The Imprint: the append-only index (records little-endian, a torn tail ends the read, duplicates folded, the load bounds upstream's own), the crash journal (`pending` — 48 bytes, the "IMPRINT1" magic, a Sha256 checksum, `begin_write`'s atomic part-rename, a second write refused while one stands), the LRU (`touch`, `victim`, `best`'s prefix-and-starts match with `same_below`'s exact-`at` rule), the cross-identity sweep (least recently opened first, `fits` under the cap), the open stamp (root/clock + dir/used, each through a part-rename), `os_build` (sysctl kern.osversion), `default_root`, `make_path` (0700 each level). Upstream's three imprint tests ported whole — the reopen (the `best` orderings assertion for assertion), the LRU, the sweep (the 108-byte identity arithmetic included) — plus the two I/O fault tests, and the ownership test in the form Rust's ownership makes automatic. **The keys**: `key_of` is Wyhash (seed 0x1e47) over the tokens' little-endian bytes through the `wyhash-final4` crate — the reference port with the reference secret, the algorithm Zig's `std.hash.Wyhash` is built on, so the learned trees stay byte-compatible between the engines; the definitive Zig-side cross-check is the named gap below. |

The follow-up tranche (twenty-eight) landed the Store-side flow: the
`Snapshots` learned slots, `prompt_learn.zig`, the lookup's `recall`, the
fake family's disk side, and the fault suite's single-rank cases — the
`peer_*` pair still the fabric tranche's.

## Ported (Phase 2, twenty-sixth tranche — the live-parity fixes)

The tranche's gate: both servers — the Zig binary and the port — on the
pinned checkpoint, every observable surface diffed live. What it caught
and fixed, each verified against the running Zig server afterward:

| The divergence | Upstream | Rust | The fix |
|---|---|---|---|
| The prompt cache on the pinned family | qwen35.zig arms no store: a rerun's `cached_tokens` stays 0, /v1/memory has no plan section, no cache lines | The tranche-21 wiring: 5,358 cached tokens on a rerun, the plan, the nemotron serve lines | The disarm — `with_cache`, the budget plan and the `prompt_cache` Info flag all went from this family's serve; `prompt_cache.rs`, `snapshot.rs`, `cache_fit.rs` stay as the ported machinery for the family that arms one, their tests green. The E2E now asserts the upstream behavior (a rerun reports 0, the greedy reply identical) |
| The serve log | `[tensorfold]` lines on stdout: the chunk-plan line (server.zig:114, thousands commas) then the serving line of serve.zig:150 — `serving {name} at http://{host}:{port}/v1 (sampling: {s}; drafts: {d}; context: {c}; loaded in {t}s)` — nothing while loading | stderr lines in the port's own format, the loading/loaded lines, the cache lines | Upstream's exact two lines on stdout, the `commas` formatter, `shownSampling` (the defaults from generation_config.json under the flags, main.zig:104), the load time in the serving line; the loading/loaded lines went. The E2E reads stdout now |
| The unknown paths | `{"error": {"message": "unknown path {p}"}}` (routes.zig:82) | `{"error": {"message": "unknown route", "type": "invalid_request_error"}}`, and axum's bare bodies beyond the registered routes | Upstream's exact body from the gated routes and a router-level fallback carrying the original path — unmatched paths answer upstream's words |
| The /metrics render | metrics.zig:97-158's order, family for family: the kv_cache ratio and perc gauges (a pool-0 line when no streams), the keeps-gated cached and prefix families, the process gauges, the device gauges when the engine counts, the decode help's whole sentence, disconnections last | The port's own order, the kv_cache families absent, `plain_only` wrong | The render rewritten in upstream's order with every family; `/metrics` now byte-identical between the two servers (202 lines, only the live process gauges apart) |
| The prefill step | qwen35's own `const chunk = 128` (qwen35.zig:52) — the step the chunk plan floors to | The nemotron path's device rule (2048 here) | The family's constant, `Options::DEFAULT_CHUNK`; the chunk-plan line now says 128 as the Zig server's does |
| `plain_only` | qwen35 never sets it — "drafts: on" in the serving line | `plain_only: true` ("the 2B checkpoint has no draft head") | Unset, as upstream's Info leaves it |

## Ported (Phase 2, twenty-fifth tranche — the JSON writer)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/server/json_write.zig` | 170 | `crates/server/src/json_write.rs` + `PythonJson` | ``json.dumps`` byte for byte: the `", "`/`": "` separators, the short escape table, the `\u00xx` of the controls and DEL, `ensure_ascii`'s `\uxxxx` and the astral planes' surrogate pairs, and the float text — Python's `repr` with the NaN/Infinity spellings (the port's `pyrepr::float_repr` already was the rule; `float_json` wraps it). Every JSON reply now carries these bytes: `PythonJson`, a responder with the `application/json` type, replaces axum's `Json` at every route, and every SSE event's `data:` payload is pre-serialized through the same writer. Upstream's own test cases ported verbatim (the float repr table, the spaced/compact dumps case), a corpus body byte test, and — the tranche's gate — a **live byte-parity test in the golden harness**: both servers under the same name, the models route, the tokenize ids and a frozen corpus refusal body all byte for byte, the corpus's own bytes the reference. |
| `native/qwen35.zig:38-56` the window rule | 19 | `crates/cli/src/serve.rs` | **A live byte-caught port bug**: the port served with the checkpoint's raw window in the `Info` (262,144) whatever `--context` said, and silently clamped an oversized flag; upstream serves under the flag or the native window, refuses one outside its range with "--context must fit the Qwen checkpoint's positive context window", and the backend's capacity and the reported window are the same one. The models route, the context refusals' wording and the memory snapshot all read the served window now. |
| `status_routes.zig:37` the models `created` | 2 | `routes.rs`'s models | The other byte-caught one: `created` is the clock read per models request, not a constant 0. |

## Ported (Phase 2, twenty-fourth tranche — the Responses API)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/server/responses_translate.zig` | 344 | `crates/server/src/responses_translate.rs` | A Responses request as the chat completion that runs it: the input items as chat messages (a turn's reasoning, text and calls one assistant message, a call's output a tool message, the call output's text parts joined), the offered tools, the tool choice (none/auto/required/a function/`allowed_tools` filtering by name), `text.format` as a `response_format` (text/json_object/json_schema), and the echo object the Response carries — every field with its default. Every refusal wording mirrored char for char against the frozen corpus (`zig/tests/server/golden/responses/`): the four refused fields, `include` (each entry pyStr'd, an object's keys, a string's characters), the truncation, the metadata bounds (16 pairs, keys 64, values 512), the input shapes, the item and content-part types in Python's quotes, the missing parent. Six tests. |
| `src/server/responses.zig` | 486 | `crates/server/src/responses.rs` + the routes | The whole surface: the in-memory store (1,024 entries, 256 MiB, put replaces by id and evicts oldest, a stored response's messages the added ones plus its output items translated back), the chain walk for `previous_response_id` (each read entry moves newest, the missing parent the exact refusal), GET/DELETE on the collection and its ids (the 404s naming the id with `param: response_id`, the empty id for the collection, the unknown-path refusal for a GET on the collection and a POST on an id), and the Reply machine — reasoning, message and function_call items in order, their `response.*` events with counting sequence numbers, the item close on a kind change, the usage mapped, incomplete on a length with its reason, an all-reasoning completion still a message, the store put on a finish, `response.failed` on an error chunk or a stream that ends early (nothing stored). The streamed path rides the chat bridge; the context refusal streams created, in_progress, failed. Ten tests, plus the router-level 404s in `routes.rs` and live E2E probes (the whole object, the stored chain with GET/DELETE/orphan, the streamed events, the refusal shape). |
| `openai.zig:105 replyModel` | 8 | `crates/server/src/chat.rs` `reply_model` | The model a reply names: the request's own when it names a served id, else the served name. The chat route's whole and streamed bodies had hardcoded the first served id — right for a one-id server, wrong under aliases; both now read it, and the Responses base does too. |
| `openai.zig:376 wholeBody` | 30 | `crates/server/src/chat.rs` `whole_body` | Extracted from the chat route's inline construction: the Responses route feeds its machine the very body the chat route sends (choices, usage, the extras) — one whole-body builder both share, as upstream's one `wholeBody` serves both. |
| `openai.zig:267` the chunk's delta wrap | 2 | `crates/server/src/chat.rs` `chunk_body` | **A live-caught, port-wide bug**: upstream wraps a bare string delta as `{"content": text}` at the chunk body; the port passed it raw, so every streamed prose chunk since the real-streaming tranche carried `"delta": "text"` where upstream sends `"delta": {"content": "text"}`. The whole-reply golden couldn't see it (the wire shape, not the content, was wrong) and the E2E's loose `contains` didn't pin it — but both translated surfaces starve: the Messages machine and the Responses machine read `delta.content` and got nothing, so an Anthropic or Responses stream opened and closed with no text. The wrap restored, a unit test locks the shape, and the E2E now asserts the wire shape on the chat stream and probes a Messages stream live for the first time. |
| `messages.zig:137 textPart` | 4 | `crates/server/src/messages.rs` `text_part` | Shared by the Anthropic and Responses translations as upstream shares it; the Anthropic translation's private copy folded in. |

## Ported (Phase 2, twenty-third tranche — the tokenize routes)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/server/tokens.zig` | 114 | `crates/server/src/tokens.rs` + the routes in `routes.rs` | vLLM's /tokenize and /detokenize (both under /v1 too). Tokenize: a body with messages runs the chat route's own machinery for the ids it would run (normalize, tool arguments, the active tools, the thinking fields, the template render); a plain prompt encodes, `add_special_tokens` honored. `return_token_strs` carries the pieces beside the ids. Detokenize: one prompt a request (the nested single-prompt shape un-nests), every id an integer then in the vocabulary's range. `max_model_len` the engine's window when it reports one. Tests: the validations and the flags; the E2E gate probes both live (a round trip, the messages render, the token strings, a special id). |
| `hf_text.zig:225 encodeFn` | 14 | `crates/core/src/tokenizer.rs` `encode_special` | The add-specials encode: upstream hand-reads the post-processor's specials into a prefix/suffix (TemplateProcessing, Bert/Roberta, Sequence recursed); the port runs that very processor — the crate's `encode(text, add_special_tokens=True)`, the reference behavior upstream imitates (ADR-003). Tested: the wrap on the fixture's template. |
| `hf_text.zig:233 decodeFn` | 8 | `crates/core/src/tokenizer.rs` `decode` | A fidelity gap the tranche caught: upstream's one shared decode keeps flagged specials as their own text (`skip_special_tokens=false`); the port's dropped them. Invisible on the pinned family — its think markers are `special: false` added tokens, and the eos is stripped before any reply decode — but a raw special id (an eos on /detokenize) came back empty. The decode keeps specials now; the golden harness still byte-identical. |

## Ported (Phase 2, twenty-second tranche — the remaining server surfaces)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `status_routes.zig` | 175 | `routes.rs`'s health + dashboard + stats | /health upgraded from the Phase 0 stub to the status line's copy: status ok, the model and its ids, the lane bound, warming, the memory counters, the live line (the connections, the waits, the decode/prefill rates). /dashboard the opt-in one-file page (dashboard.html copied byte-identical, served when --dashboard); /stats its JSON poll — the counts, the rates, the running tokens, the memory. The metrics' counters gain the totals read. |
| `live.zig` | 40 | `crates/server/src/live.rs` | /health's live: the connections (running + waiting), the waits, the decode and prefill rates rounded to one decimal (Python's round(x, 1), tested). The terminal line's other half rides with the CLI's serve loop, which the port's axum serve does not draw. |
| `memory_routes.zig` + `process_memory.zig` | 170 | `memory_routes.rs` + `process_memory.rs` | The authenticated sizing snapshot: the schema, the window and its fitted flag, the process footprint (rusage_info_v4, the indices verified by a live reading — the port's first guess at the ABI's field order failed its own test, the fix the same field upstream's extern struct names); the device counters (the engine's Memory); the prompt-cache plan's every field. Every unknown omitted. Two tests (the omission rule, the live reading). |
| `request_log.zig` | 40 | `request_log.rs` | Each chat body appended as one JSON line, every image part's URL redacted, the background work skipped. Wired at the prepare (openai.zig:123), the Config's TENSORFOLD_REQUEST_LOG already set. Two tests (the redaction, the one-line append). |
| `fields.zig:280 validateModalities` | 16 | `fields.rs` `validate_modalities` | Text in, text out: the six media fields refuse, the modalities array its one text shape passes. Tested over every field and the shapes. |
| `warm.zig` + openai.zig:363 warmNext | 85 | `warm.rs` | The next turn's prompt prefilled in the background after a whole reply: the message as its client got it (the content null when calls), the shared tokens found by two renderings agreeing up to the next turn's own text, the warm request (prompt-only, background, its whole prompt the history, the rewind, the chunk starts, the reply spans). The Reply gains the thinking and effort it carries upstream (chat.zig:43). The Info's warm_turns gates it — the pinned family never reports it (upstream only the Qwen 2.7 host does), so the port's reply is never prefilled ahead either; the machinery is ready for the family that sets it. |
| `decisions.zig` | 443 | `decisions.rs` + the route | The whole /v1/decisions route: the unknown-field refusal (the first unknown named, sorted), the version check, the temperature (a number above 0), the kwargs (enable_thinking false or unset), the ids (blank refused, repeats named); the wordings — a choice's 2-to-26 alphabetised options (names not blank or line-broken, repeats folded), a score's 2-to-10 levels, a yes_no pair; the prompt rendered with thinking off; the answer position's open think block refused (`THINK_OPEN` searched — not the channel markers' empty open, a live-caught bug: `rfind("")` matches everywhere); the context fit; the labels one fresh token each; the scoring through the engine hook (the port's Metal host refuses `Unsupported`, exactly the pinned family's upstream behavior — "decision scoring is not supported by this engine yet"). Seven tests: the validations, every wording, the think check, the softmax and label mass. |
| `server.zig`'s engine keepalive | — | not ported | The idle GPU ticker (`core/keepalive.zig`, armed by --keep-warm) needs the engine's keepaliveTarget the Metal backend does not report in this port; the flag's serve-level handling (the keep-warm seconds in the Config) is present. |

## Ported (Phase 2, twenty-first tranche
## Ported (Phase 2, twenty-first tranche — the retained-prefix store live)

> **Erratum (tranche twenty-six):** this tranche wired the store onto the
> pinned family, citing upstream's *nemotron* path (metal.zig:154-166) —
> but upstream's qwen3_5 host (qwen35.zig, 61 lines) arms **no** store at
> all: it serves cache-less, its reruns report no cached tokens, its
> /v1/memory carries no plan. The tranche-twenty-six fixes below disarmed
> the port's wiring to match; every entry in this table stays as the
> faithful port of the machinery, waiting for the family that arms one.

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/snapshot.zig` | 144 | `crates/qwen35/src/snapshot.rs` | The kept state for this family's layout: the linear layers' delta recurrence and conv (fixed bytes) plus the attention layers' key and value rows for [0, at), copied on the host (the state's buffers shared memory, the pass's commit synchronous); `bytes` (the storage a state takes), save, restore (the committed state replaced, the rows the cache's length), the `Cached` Snapshots face (save through the backend's per-stream cache, `restore` = `error.BackendRestores` — the pass restores itself), and `restore_reuse` — the backend's own restore from the Reuse's pointer. The size test mirrors upstream's. |
| `families/nemotron/backend.zig:292-310` | 20 | `crates/qwen35/src/backend.rs`'s prefill | The reuse path: a kept prefix restores into the fresh cache before the first chunk (the resumed position the stream's `cached`, a failed restore `reuse_failed` from 0); each mark the pass stands at fires the hook (the cache keeps the state there). The cache registers before the loop — the hook's save reads it mid-pass (the ADR-013 topology: the pass's mutable use and the hook's between-chunk reads do not overlap). |
| `lane_host.zig:41/60-83/260/339-345/384` | 50 | `crates/lanes/src/lane_host.rs` | The host's store (`with_cache`, behind an Arc's uncontended lock for the hook's re-entry), the Job's entry/marks/kept0/started, the submit's lookup (the Reuse the Spec carries — the saved state's pointer, the marks leaked to 'static, the kept closure), the kept hook (the report first, the store's keep), the reported (the restore stood or failed; the borrow releases), the prefilled moment's report, the end paths' (`take_cancels`'s both, `deliver`'s finish, `fail_all`). **A live-caught deadlock**: the admission held the job's mutex through the prompt pass while the hook re-entered the same job — the Request's facts are all Copy, so the admission reads them under one short lock, drops the guard, and the pass runs unlocked. |
| `native/cache_fit.zig` | 99 | `crates/cli/src/cache_fit.rs` | The budget plan: fit (the 70% cap, the room past the footprint and the 2 GiB margin, the given-budget refusal unless `over`), the RAM and footprint readings (sysctl's hw.memsize, proc_pidrusage's ri_phys_footprint), the plan the Info reports. Both upstream tests mirrored assertion for assertion. |
| `native/metal.zig:42-45/152/154-166` | 16 | `crates/cli/src/serve.rs` | The prefill step (M5-or-later with a 48 GiB working set 8192, else 2048 — the step the chunk plan and the planned marks floor to), the Info's `prefill_step` and `prompt_cache_plan`, the store constructed over the backend's snapshots with the Metal rules (lookahead 1, planned), a 0-byte budget running the host without it. The device's name and working-set cap read through the backend. |
| `cli.zig:69-70/243` | — | the serve flags | `--prompt-cache-gib`, `--prompt-cache-over-cap`. |

The E2E gate probes the cache live: a 5,400-token conversation's rerun **resumes 5,358 cached tokens** and answers identically to the un-cached first run — the store's core invariant (a resumed pass equals a fresh one) held on the real Metal lanes.

## Ported (Phase 2, twentieth tranche
## Ported (Phase 2, twentieth tranche — the retained-prefix store's core)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/prompt_cache.zig` | 528 | `crates/lanes/src/prompt_cache.rs` (new) | The exact-prompt-reuse Store whole: the Snapshots contract (the four required methods — bytes, save, restore, drop — plus the optional charged/spare/trim/reuses; the port a trait with the optional ones defaulted, the Send bounds off as the store lives on the host's own thread), the Rules (lookahead, planned, grid, min_gap, min_prompt, warm), the Entry with its **stable id** — upstream hands pointers around while the port's Vec shifts on eviction, so the lookups and the victim choice carry ids instead (a faithful equivalent of the pointer identity, the one place the port's shapes differ), find (a kept token prefix with matching canonical spans through its position, leaving at least one row), keptNear (the rewind served by a state under min_gap before it), begin/beginRewind (restore the longest prefix, plan marks; a failed restore prefills from the start and drops the state), lookup/lookupRewind (the endpoint's and rewind's bytes weighed, the shared cuts noted, the room reserved before the pass), reserve (the evictions made before it), fitting/fittingRewind (the budget's selection), resumed, marks/marksRewind (the history, the rewind however near, the stable prefix with the last prompt, the shared blocks, min_gap apart, past the resume point, before the end), keep (the same state again no copy, spare storage first, the trim inside the budget, superseded-first eviction), victimBut/before (superseded oldest-first, the rewind last, shared only as LRU), clear, forget. |
| `core/prompt_cache_test.zig` + `prompt_cache_rewind_test.zig` | 774 | the test module | **Nineteen tests**, the upstream core and rewind suites mirrored assertion for assertion: the growing conversation resuming each turn, the lookahead keying, the planned chunk starts, the grid, the eviction order and the refused past-budget state, the failed copy and restore, the marks' every rule, min_prompt, the shared system cut outliving cold prompts, the rewind edit-resume, the one-state budget's endpoint priority, the planned floors, the warm endpoint, the grid rewind, the evict-rewind-last, the shared first turn, the refused count, the min_gap resume, the warm pass's keep. The fake family shares its state through a handle the way upstream's vtable pointer does (the pass reset keeps the failure flags — a first port bug the tests caught). The learned-disk and peer suites (prompt_imprint, --learn, the paired vtables) ride later with that layer. |

Not yet wired: the lane host's `cache` hooks (lookupRewind at admission, the Job's entry/marks, the keep through the pass — lane_host.zig:339), the family-side Snapshots for the Metal state (families/nemotron/snapshot.zig's equivalent in the qwen35 backend), cache_fit's budget plan, and the serve flags (`--prompt-cache-gib`, on by default upstream — the pinned server currently runs without the store, a divergence this tranche's core readies closing).

## Ported (Phase 2, nineteenth tranche
## Ported (Phase 2, nineteenth tranche — prompt caching's request fields)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `chunk_plan.zig` | 169 | `crates/server/src/chunk_plan.rs` (new) | The prefill chunk starts: the Plan (the step, the openers, the assistant header, the min chunk), the resume points, the starts (the first marker `min_chunk` or more on, else step tokens on — too-near markers merged into their chunk), withCut (a harness cut joined, nearer starts dropped). The message markers read from probe conversations at open (four exchanges rendered pairwise, the pieces every message of a role starts with, a template that renders the last reply differently gaining its opener past the difference, the assistant header common with a special first token). Both upstream tests mirrored assertion for assertion. |
| `prompt.zig:15-30` — renderIds + the dangling close | — | `chat.rs` `render_prompt` | The rendered prompt with a dangling think opener closed: with thinking off and a generation prompt, a template ending on the opener the reply writes itself (upstream's separate `think_open` constant, reply_text.zig:8) gains the close token. **The golden harness caught a real bug here**: the port's first check compared against the markers' own open — upstream's `think_markers.open` is genuinely the empty string (templates that use these markers leave the opening to the template) — so every whitespace-ending prompt matched the empty constant and gained a spurious close token, diverging the prompt by one byte and the reply by a leading newline; the byte-exact comparison caught it immediately. |
| `prompt.zig:104-125` — history and rewind | 25 | `chat.rs` `history_len`/`rewind_len` | The no-generation render's length when it prefixes the prompt (a template with no suffix falls to the prompt less one, so nothing retains everything); where the latest user message starts — its content swapped for the invisible separator, the first difference — a caching engine only (the Info's `prompt_cache`). history_len tested. |
| `prompt.zig:127-134` + `chat.zig:173-177` — the system prefix and the shared cuts | 10 | `chat.rs` `system_prefix_len` + the request build | The reusable system prefix (a probe in place of the first user message, 512 tokens at least), with the shared-prefix cuts [len-2048, len-512, len] the request carries. |
| `prompt.zig:36-82` — generation prompts and reply spans | 25 | `chat.rs` `generation_prompt`/`reply_spans` | The template's generation suffix (with and without thinking, probed once a request), and the earlier replies' spans — from each turn's generation prompt end through its closing stop token — onto `Request.decode_spans`, which the lane core validates (the construction always canonical). |
| `chat.zig:192/197` — the chunks and the tools json | 4 | the request build | The prefill starts with the harness cut (the system prefix less one, so a fresh session resumes its whole harness); the offered tools as compact JSON on `Request.tools_json` (the port sent an empty string). |
| The request's cache fields | — | the request build | `history_len`, `rewind_len`, `shared_prefixes`, `chunks`, `decode_spans` all set — every field of upstream's request build that the port left defaulted. The engine's retained-prefix store that consumes them (`core/prompt_cache.zig`, 528 lines) is the lane-side feature they await, as the lane host's doc notes. |
| `server.zig:113`/`hf_text.zig:215` | — | `state.rs` `with_engine`/`core` `is_special` | The chunk plan read once at open when the engine prefill-steps (the pinned Metal engine steps 0, so its plan is the default — the code path complete, the pin unchanged); a token's added-special check, the markers probe's gate. |

## Ported (Phase 2, eighteenth tranche
## Ported (Phase 2, eighteenth tranche — compaction)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `compact.zig:44-80` — the thresholds | 40 | `compact.rs` | reserveTokens (auto: the bigger of 15% and 16384; a fraction: the window minus its threshold), noteBudgetTokens (≤8192, four fifths of the reserve), keepTokens (the override else min(20000, a quarter)), threshold (floored, clamped), over (the sum over the reserve or the fraction's threshold). Tested, the boundary sums included. |
| `compact.zig:105-180` — the rebuild | 80 | `compact.rs` `rebuild` | The marker (the last "Memory of the earlier conversation:" message) and the stored note by conversation hash; the skip the covered prefix; the kept tail from keptStart (the earliest cut whose messages fit the keep budget) clamped past the prefix; the split at a kept assistant's turn start; the middle collected; the note and the split each generated through `update`; the retry loop — the paths (the note's own Files section and the conversation's call arguments) read, the note finished (the body without the sections the rebuild writes, the split head, the files head), the conversation assembled (the prefix sans the marker, the note under the template's late-system role, the split as a user message, the tail), re-prepared — a context-length refusal first drops the split, then cuts further back through nextCut with the dropped piece noted in; the store written on success. Upstream's `preparing` release has no port shape (noted with the split). |
| `compact.zig:130-181` — the note generation | 55 | `compact.rs` `update`/`one_note` | Chunks of messages that fit the window minus the note budget, each one a greedy 1024-token generation with thinking off through the shared prepare — the previous note carried, the transcript with the calls' arguments; a context-length refusal retried measured (max_tokens 1, the room past the rendered transcript), then given up keeping the previous note; the note stays a drafted generation when replies pass --no-drafts. |
| `compact.zig:196-211` — the kept tail | 16 | `compact.rs` `kept_start`/`count_range` | The messages counted by their transcript lines' tokens (role, content, the calls), the earliest cut holding the keep budget. |
| `compact.zig:213-237/239/347-530` — the message math | 90 | `compact.rs` | The pure half: prefixLen, findMarker, markerBody, splitIndex, nextCut, lastUser, countBetween, collect, lineOf/transcript/appendCalls, pathsFromNote/pathsFromMsgs/addArgs, addUnique, withoutExtra, finishNote, assemble (the late-system role, the empty user turn). Six tests, the upstream shapes. |
| `compact.zig:83/88/78` — the stamp, the prepare, the run | 25 | `compact.rs` `stamp_reply`/`prepare_compact`/`run` | The stamp (the context fields beside the runtime's, the compaction object when compacted); the compact-aware prepare (the plain one kept when the request fits, the rebuild when it does not or the window refused it); the run (prepare, generate, stamp). The routes: the chat whole path and generate_with go through `chat::run` (the compact-aware entry, chat.zig:258), the stream through `prepare_compact` with the stamp's object riding the bridge (openai.zig:465/521). The chat route had bypassed `run` — the plain generate called directly — found and fixed while testing the live probe. |
| `compact_mem.zig` | 86 | `compact_mem.rs` | The whole file: the conversation key (the first system and first user, compact JSON, the first sixteen hex characters), the covered-prefix hash, the load (the note .md, the covered .json, the bare note without it), the store (the atomic rename). Two tests, the store round-tripped under a temp directory. |
| `server.zig:305` — lateSystem | 6 | `state.rs` `late_system` | The template probe: a system message past the first exchange renders its text — the role the note assembles under ("system" or "user"), read once at open. |
| `serve.zig:119-121`/`cli.zig:243-252` — the flags | 8 | `cli/src/serve.rs` | --compact-at (auto or a fraction in (0, 1]), --compact-keep, --compact-memory. |

The E2E gate probes compaction live: a second server with the fraction forced low and the keep small answers a twenty-turn conversation with its middle compacted — messages_compacted > 0, the kept tail small, the note the model wrote with its own generation counted, the note store's files written, and the reply answered from the rebuilt conversation (29s, the note a real generation).

## Ported (Phase 2, seventeenth tranche
## Ported (Phase 2, seventeenth tranche — the prepare/generate split)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `chat.zig:131 Prepared` + `chat.zig:145 prepare` | — | `chat.rs` `Prepared`/`prepare`/`generate_prepared` | **The structural split compaction needs** (compact runs prepare, discards, re-prepares): the port's `generate` was one monolithic fn; now `prepare` — every check, the render, the context window, the gates, the budget, the request build — answers a `Prepared` (the request plus what the finish reads: the thinking, effort, sampling mode, drafts, stops, the logprobs count, the received instant), and `generate_prepared` submits and finishes it. `generate` is the thin pair upstream's `chat.generate` is. Upstream's `preparing` count (the queue admission compaction releases) has no port shape yet — noted. |
| `chat.zig:258` — the stream through the same prepare | — | `chat.rs` `submit_streaming` | The stream's own duplicated request-build (the checks, the render, the gates — half of submit_streaming) collapses into the shared `prepare`; the stream differs only in its mailbox, as upstream's does. |
| `compact.zig:106-110` — the stamp's context fields | 5 | `chat.rs` `runtime_objects` | The runtime object carries `context_window` and `context_used` on every reply — the part of compaction's stamp that is always on; the compaction object itself arrives with the compaction tranche. The `StreamStart`/`Bridge` carry the window for the streamed last chunk. Tested. |

## Ported (Phase 2, sixteenth tranche
## Ported (Phase 2, sixteenth tranche — structured output)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `grammar.zig` | 101 | `crates/server/src/grammar.rs` (new) | The whole file: the six field names; `spec` — response_format's three names (json_object the bare JSON kind; json_schema needing `json_schema.schema`, a string parsed with the decoder's bare message, a bool the empty schema or null, an object kept as Zig's wide JSON text; anything but text/json_object/json_schema refused with the value's Python repr), the guided fields by name, structured_outputs' sorted keys with the unknown refused by name and the first sorted known key winning; `refusal` — a grammar beside a required call names its field. The full shape and refusal matrix tested, the messages character-for-character. |
| `openai.zig:145-146` | 2 | `chat.rs` both request paths | The refusal before anything else; the grammar fields ride the fields object's passthrough (the spec reads them there, as checkFeatures' `f` does). |
| `server.zig:179-183` — checkFeatures' grammar branch | 5 | `chat.rs` both request paths | The spec on the fields object; the engine must report `structures` (nothing in the upstream tree sets it, so the refusal is the live behavior, as with the call gate); the Structure onto `Request.structure` — the leaked text, `after` the think-close token when thinking rides. |
| `openai.zig:155` — the logprobs structured check | — | `chat.rs` | The exclusions now count the grammar fields' presence, closing the gap the logprobs tranche left. |

The E2E gate probes both refusals live: `response_format: {"type": "json_object"}` refuses with the not-supported-yet message (the pinned Metal engine, exactly as upstream), and a malformed `response_format` refuses with the grammar's own words before the engine check.

## Ported (Phase 2, fifteenth tranche
## Ported (Phase 2, fifteenth tranche — the thinking budget and the loop guard)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server.zig:104-110` — the think close tokens | 7 | `state.rs` `Text.think_close`/`think_close_end` | The tokens that close a think block — the newline, the plain think-close token (the literal verified by hexdump; the channel markers' close does not stand in), the two newlines after — read once at open, empty without the token. |
| `chat.zig:198-204` — the budget and the guard | 7 | `chat.rs` both request paths | The budget from the fields (a truthy non-int reads as none, an unset one as the server's configured default), the loop guard only when the close tokens exist; the close and its end token ride the request only when a budget or a guard asks; the budget clamped to the u32 the engine takes. |
| `chat.zig:207` — the admit's budget | — | `chat.rs` | The logprobs admission now reads the real budget (it took a hard 0; the logprobs exclusion still refuses a truthy thinking_budget first, exactly as upstream orders them). |
| The engine's side | — | `lanes` (was ported) | The stream's budget forcing — the close begun at the budget, the rest forced after it — and the loop guard's think detection; the lane host passes the request's fields through (the `Request.think_budget`/`think_close`/`think_end`/`loop_guard` fields existed unused). |

The E2E gate now probes the budget live: a `thinking_budget: 8` request answers with its reasoning tokens bounded (the forced close), the reply continuing — the whole chain through the real Metal lanes.

## Ported (Phase 2, fourteenth tranche
## Ported (Phase 2, fourteenth tranche — logprobs)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `tokenizer.zig:198 tokenBytes` | 14 | `crates/core/src/tokenizer.rs` `token_bytes` | A token's exact, possibly incomplete UTF-8 bytes; None without a decoder (the context-dependent case). The byte-level alphabet maps each char to its byte, the port runs the crate's decoder on the piece. |
| `fields.zig:265 probabilityOptions` | 16 | `crates/server/src/fields.rs` `probability_options` | n must be 1; logprobs a bool (present-and-non-null, false unset); top_logprobs 0-20 requiring logprobs: true; the unsupported refusal. The full shape matrix tested. |
| `logprobs.zig` | 55 | `crates/server/src/logprobs.rs` (new) | The whole file: `admit` — the rows cut where the text is, thinking needing the end-of-thinking token, the budget refusal — and `value` — after the first end-of-thinking token and dropped framing newlines, a row a token (the rows out of step or a forced token failing the reply), each `{token, logprob, bytes, top_logprobs}` with the token's own bytes whole. `admit` tested. |
| `openai.zig:124/150-158` — the request gates | 10 | `chat.rs` both request paths | The exact_bytes gate (logprobs asked, the engine reports them, the tokenizer gives bytes); the exclusions — nonstreamed chat without tools, stop strings, structured output or a thinking budget — with the streamed path refusing them outright. |
| `chat.zig:72/92/207/552` — the rows and the value | — | `chat.rs` | The Mailbox collects the Logprobs events (the stream mailbox drops them, as streams refuse); the request carries the admitted count; the finish builds `choices[0].logprobs` over the eos-stripped tokens, its failures other-kind; the whole body carries the field when the request asked (openai.zig:395). |

The pinned model's live behavior, asserted by the E2E probe: **the Metal lanes have no first-row producer upstream (only the CUDA lanes and the fake test backend implement one), so Metal-served models refuse logprobs** — "logprobs are not supported by this model or backend" — and the port refuses identically (the engine reports `logprobs: false` on Metal, exactly as upstream's Info defaults). The value formatting rides backends that report rows.

## Ported (Phase 2, thirteenth tranche
## Ported (Phase 2, thirteenth tranche — tool_choice and the call gate)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| The render's tools | — | `chat.rs` all three render paths | **A render gap fixed**: the core's `RenderOptions.tools` existed but the server never passed it — templates rendered without the offered tool definitions, so a request with tools prompted a model that had never seen them. All three paths (generate, streaming, count_tokens) now render with `tool_specs.active`'s list. |
| `tool_specs.zig:58 active` — the choice filters | — | `tool_specs.rs` (was ported) + the wiring | The active list now flows everywhere upstream's `input.tools` does: the render, the fields flag, the gate, and **the parse** — `attachCalls` and the streamed bridge parse calls against the filtered list, so `tool_choice: "none"` leaves a reply's call markup as text and a named function gates the parse to itself. The chat and Messages routes compute the list; its refusals (the tools-shape and unknown-tool messages) are `other`-kind. |
| `openai.zig:154` — tool_call_required | 2 | `chat.rs` both request paths | The fields object carries the flag a required or named choice sets, with tools offered. |
| `server.zig:184-203 callForm` | 20 | `chat.rs` `call_form`/`find_call_form` | The template's tool-call form read from a rendered probe (an assistant tool call, no thinking, no generation prompt): the last call opener before the probe's function name — ties to the greater opener — the text between them the lead, the one byte after the name the tail; a failed render reads as no text; an opener the tokenizer knows alone counts when the probe shows no name. The pure finder tested over the XML, JSON and Gemma probe shapes. |
| `server.zig:162-178 checkFeatures`'s gate branch | 17 | `chat.rs` `call_gate` | The required choice's gate: the template must mark calls (its opener a token the tokenizer knows — the refusal names the openers upstream names, verified by hexdump), the engine must enforce gates (the second refusal — `Info.call_gates` is false everywhere in the upstream tree, so the gate never sets in practice, exactly as upstream); the gate names the offered tools for the XML form, the think block it opens past (the markers' open token, else the plain think opener), and rides `Request.call`. |

Not yet: the gate's lane-side consumers ride unported paths (lane_host.zig:393's `loneFits` condition — the lone-drafting path; serial_host.zig:185's refusal — no serial host in the port), and the generation-side forcing itself does not exist in the upstream tree either (the gate is server wiring awaiting engine support, which is why `call_gates` is false everywhere). checkFeatures' grammar branch (structures) remains with the structured-output work.

## Ported (Phase 2, twelfth tranche
## Ported (Phase 2, twelfth tranche — the refusals and the context window)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `errors.zig` | 62 | `crates/server/src/errors.rs` (new) | The refusal kinds and their statuses (request 400 with the type, context_length 400 with param and code, capacity 503, other 400 message-only, server 500), the context limit's wording, `Refused` as the failure currency (the Cx port), `errorBody`/`wrapError` with the param ("messages" here; "prompt" rides the completions surface when it ports). Tested. |
| The failure channel | — | `chat.rs`/`anthropic.rs` | `Reply.failed`, `generate_with` and `submit_streaming` carry the structured refusal; the routes shape the bodies from the kind — the string-matching that mapped three messages to statuses is gone. |
| `chat.zig:238-242` — the engine's own failures | 5 | both request paths | The messages upstream sends: the busy lane a capacity ("the engine is busy; retry shortly" — the port said less), the closed scheduler an other ("the scheduler is closed" — the port said "the engine closed" at a 503), the span layout a request ("the prompt span layout is invalid" — the port paraphrased). |
| `chat.zig:164-170` — the context window | 10 | both request paths | The room for the reply after the render: no room the context refusal with the fitted window's note; a named reply over the room the second refusal; the limit clamped to the room. `max_tokens_of` now returns whether the request named a limit (openai.zig:134's input.max_tokens), which the second refusal reads. Both messages as testable builders, asserted character-for-character. |
| `openai.zig:348/461` — streamedContext | 12 | both stream branches | A context refusal on a stream reaches the client inside it, upstream's way: the chat surface opens the SSE, the role chunk when no tools, the wrapped error chunk, [DONE]; the Messages surface message_start, then the typed error event, and no message_stop. |
| `anthropic.zig:74-76` — the Messages error status | — | `anthropic.rs` | The refusal's status by its kind (the capacity 503 upstream maps; the port string-matched). |

A deliberate divergence, noted: upstream opens the SSE before the prepare-time checks, so a non-context prepare refusal on a stream is dropped after the headers (openai.zig's `unsent` through the opened wire, anthropic.zig:88's `if (wire.opened) return`); the port runs the checks before the stream opens and answers the clean 400/503 the refusal names — the client sees the error instead of a truncated stream.

## Ported (Phase 2, eleventh tranche
## Ported (Phase 2, eleventh tranche — the sampling chain)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fields.zig:56-90` — parseNumbers, toInt, toFloat, digitRun | 50 | `crates/server/src/fields.rs` | The body with its numeric fields as numbers: the integer fields (max_tokens, max_completion_tokens, seed, thinking_budget, top_k) as ints — an integral float or a numeric string counts, `pyIntText`'s digit runs and leading zeros read as Python's int() does — the rest as finite floats; min_p between 0 and 1; a negative top_k the zero it means; the one refusal message per shape; the stop validation re-run as upstream's side effect. An integer past 64 bits refuses where upstream keeps its i128 text (the same documented deviation the seed parsing carries). Tested, the upstream test's numbers half mirrored. |
| `openai.zig:120` — parseNumbers at the route | 1 | `chat.rs` `generate`/`submit_streaming` | The coerced body at both entries: everything downstream reads the copy, as upstream's plan hands every later read the coerced body. |
| `openai.zig:134-139` + `chat.zig:151` — the max_tokens read | 8 | `chat.rs` `max_tokens_of` | max_tokens first (truthy), else max_completion_tokens; 0 means the default; under 1 clamps to 1; the u32 cap — the port read max_tokens alone as an unsigned field and turned 0 into 1 instead of the default. |
| `openai.zig:139-155` — the fields object | 15 | `chat.rs` `SAMPLING_KEYS`/`fields_object` | The sampling-ish passthrough (temperature, top_p, top_k, min_p, seed, priority, draft, thinking_budget, ignore_eos, stop) with the request's thinking fields beside them; the grammar fields and tool_call_required ride it upstream with the features that read them. |
| `server.zig:135-160` — resolveSampling, merge, number, seedBits | 30 | `chat.rs` `resolve_sampling`/`seed_bits` | The server's default sampling (`--temperature`'s config) parsed and merged under the request's fields — the port never honored it: a server default temperature now samples every request; the temperature gate (0 or less greedy); the greedy-only engine's refusal, its message by the defaults' temperature; the seed by bits or keyed to the prompt; the clamps. Tested: the merge, the gate, the seed, both refusals. |

Not yet: the context-window refusals and the limit clamp (chat.zig:164-170's room math — the whole context_length refusal chain is unported), the Generation's server-side `stopHit` (noted before), `validateModalities`/`probabilityOptions` (the logprobs request checks), the grammar fields and `tool_call_required` (the call-gate path, with `Request.call`), and the request's `thinking_budget` (the think-close machinery).

## Ported (Phase 2, tenth tranche
## Ported (Phase 2, tenth tranche — the response extras and the effort chain)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fields.zig`'s efforts + coerceEffort + effortLevels + thinkingFields | 65 | `crates/server/src/fields.rs` (new) | The fields.zig home: the seven efforts and their order, `coerce_effort` (the nearest level the template names, ties higher; xhigh and none stay), `effort_levels` (the quoted efforts in the template, by strength), and `thinking_fields` — the effort from the body or the kwargs validated and coerced, the switch from the kwargs' `enable_thinking`, else its DeepSeek `{"type": ...}` spelling, the effort's own enable, the enable clearing a none effort. The upstream test's effort half (fields.zig:308-310) mirrored, with the levels, switch and kwargs shapes. |
| `fields.zig`'s stopOptions | — | `crates/server/src/fields.rs` | Moved from chat.rs to its upstream home; the tests with it. |
| `server.zig:102/130` — effortLevels at open, effortFor | — | `crates/server/src/state.rs` `Text.effort_levels`, `chat.rs`/`count_tokens` | The template's effort levels read once at open; the effort chain — the request's effort, else the server's configured one, coerced — now reaches the RENDER (`RenderOptions.reasoning_effort` was in the core contract but the server never passed it: a request naming an effort rendered without it). |
| `chat.zig:161` — the thinking switch | — | `chat.rs` `generate`/`submit_streaming`/`count_tokens` | The switch read through `thinking_fields` (the kwargs' `enable_thinking`, the DeepSeek spelling, the effort's enable) orelse the server's config — the port read a top-level `thinking` field the upstream surface does not. The Anthropic surface's translated kwargs now take effect. |
| `tokens.zig:101 tokenSha` | 14 | `chat.rs` `token_sha` | SHA-256 of the comma-joined ids, the first six bytes as lowercase hex; sha2 joined the server's deps. Tested against the digests themselves. |
| `chat.zig:513-547` — the runtime and speculative objects | 40 | `chat.rs` `runtime_objects` | The `tensorfold` object — enable_thinking, reasoning_effort (none when thinking off), the engine's name, tokens_per_second and seconds from the prefill's end, prefill_seconds, prefill_widths, prefill_raised, time_to_first_token from the request's arrival, sampling exact/greedy, drafts, token_sha, min_rows, the loop period — and the `speculative` counters — rounds, drafted, accepted, acceptance_rate, tokens_per_round, the proposer telemetry when it parses. One builder, both paths. Tested. |
| `openai.zig:300/521` — response_extras | 8 | `chat.rs` `response_extras` | exact_mode, the matched stop, the runtime and the speculative counters: on the whole body (wholeBody's `r.extras`) and the streamed last chunk, top level both. |
| `chat.zig`'s Mailbox marks + Stats | — | `chat.rs` `MailboxInner`/`StreamEvent::Finished`/`Bridge` | The full `Stats` kept (the widths, raised, min_rows, loop period and telemetry the inner fields left out), the prefill and first/last-token instants marked; the stream's timings stamped at the bridge (its `received` through `StreamStart`). The metrics' note now carries the real drafted/accepted/rounds (it counted zeros). |
| `chat.zig:181` — the draft override | — | `chat.rs` both request builds | `draft: false` turns the server's drafts off for the request. |

Not yet: the Generation's server-side `stopHit` (noted last tranche), the sampling object's field set (`resolveSampling`'s passthrough shape — the port reads the numeric fields directly; `temperature` as an integer, `priority` and the grammar fields ride it upstream), and `parseNumbers`/`probabilityOptions`/`validateModalities` — the rest of fields.zig's request checks.

## Ported (Phase 2, ninth tranche
## Ported (Phase 2, ninth tranche — the stop strings and the Messages stream's tool blocks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fields.zig`'s stopOptions | 23 | `crates/server/src/chat.rs` `stop_options` | ignore_eos must be a bool; stop a string, a list of nonempty strings, or null — the one refusal message for every wrong shape. Tested. |
| `chat.zig`'s StopHook | 15 | `crates/server/src/chat.rs` `StopHook` | The engine's stop check (`Request.stop`, `StopCheck`): the emitted tail decoded fresh each check, its length the longest stop's characters plus eight; true ends the reply with the engine's own `Reason::Stop`. |
| `chat.zig:186/233` + the request builds | — | `chat.rs` `generate`/`submit_streaming` | Both request builds: the hook when strings exist, `ignore_eos` emptying the eos list. |
| `reply_text.zig:194 stripTrailing` | 8 | `crates/server/src/reply_text.rs` `strip_trailing` | The model's own end tokens off the collected reply before the decode (chat.zig:474) — the port emitted them into the text before. Tested. |
| `chat.zig:388/477` — the stops in the streamed and finished text | — | `chat.rs` `Bridge::tokens`/`Bridge::finish` | The streamed text through `Stops.visible(all, true)` (the partial stop held back); the finish re-decodes the eos-stripped tokens and takes `visible(raw, false)`. The matched stop rides the last chunk. `Reply.stop_sequence` set from the raw (chat.zig:550). |
| `chat.zig:343`'s eos check on closeCall | — | `chat.rs` `Bridge::finish` | A call the model's end token left open completes only when that last token is one of the model's eos (a stop string, the length or ignore_eos ends with no completion). |
| `openai.zig:220/302` — the ids and the stop_sequence extra | ~10 | `chat.rs`/`anthropic.rs` | The reply ids by `ids.make` (`chatcmpl-`/`msg_` + 32 hex — the port's `{pid}` shape was a divergence); `stop_sequence` on the last chunk and the whole body when matched — the part of `response_extras` the surfaces read. The extras' rest (exact_mode, the runtime object, the speculative counters) still awaits the mailbox's stats. |
| `anthropic.zig:101 Wire` + the chunking layer | — | `chat.rs` `ChunkOut` | The stream bridge now emits the OpenAI-style chunk bodies (`ChunkOut::Chunk`) and its end (`Done`); the chat route sends them as SSE data with `[DONE]`, the Messages route translates them — upstream's layering (the Run's chunks through the Wire), where the port's two bridges each re-implemented the stream before. |
| `anthropic.zig:134-328 Reply` | 195 | `crates/server/src/anthropic.rs` `Reply` | The typed-event state machine, ported whole: message_start with the base message (the id by `ids.make`), the thinking block's empty signature_delta at its close, the text/thinking blocks at their first delta, the tool_use blocks — the calls assembled from the chat deltas by index, each block opening at its id and name, the arguments as input_json_delta, completion when they close as a JSON object, a second call waiting, the text that arrives while a block is open held for its close — the error chunk, the usage and the matched stop captured, `finishOf`'s reasons (tool_use/max_tokens/end_turn) and `stop_sequence`'s override, message_delta and message_stop. Two tests pin the event sequences. |

Not yet: the extras' rest (exact_mode, the `tensorfold` runtime object with its timings and token sha, the `speculative` counters — the mailbox's widths/raised/min_rows and the first-token timing still to thread), and the Generation's own server-side `stopHit` (chat.zig:368 — the port's engine-side hook ends the reply on its own thread, which the Mailbox design reads the same way).

## Ported (Phase 2, eighth tranche — the tool bodies complete)
## Ported (Phase 2, eighth tranche — the tool bodies complete)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/tool_params.zig` | 381 | `crates/server/src/tool_params.rs` | The offered tools' parameter schemas by lowercase name; the partial-JSON closer (`closedJson`, strings and escapes tracked); the decoder (`decode`) that reads a parameter's text as the schema's type — the JSON spelling, then the closed form, then Python's own (the recursive-descent `Literal` parser: True/None keywords case-insensitive, adjacent strings joined, raw prefixes, triple quotes, every escape including octal and \u/\U, Python's int spellings with underscores and the leading-zero rule, complex rejected, floats by `pyFloat`); `finite` (json.dumps allow_nan=False); the 9 upstream tests mirrored plus the literal, closer and float coverage. |
| `tool_stream.zig`'s Streamer | 200 | `crates/server/src/tool_stream.rs` | The XML-call streamer: the opener search with its `searched` bookkeeping, the `<function=NAME>` head delta (id from `ids.make`), the `<parameter=K>` openings that emit the arguments JSON incrementally, string values escaped as they arrive (`esc`), typed values buffered whole then decoded by the schema and stringified wide (Zig's non-compact writer — `zig_stringify`), the `</function>` close and the envelope's closer; the 256-char and prose-lead aborts; the three upstream tests mirrored exactly (the open-call completion, the cut value, the one-call policy). |
| `tool_stream.zig`'s TextFilter + Policy | 130 | `crates/server/src/tool_stream.rs` | The streamed-prose filter (the close held back by characters, the partial opener held, `(?:NAME:)?tool_call` any case) and `parallel_tool_calls: false` on it: `maxCalls`, `text`, `flush`, `content`, `parsedContent` (whole envelopes kept, the rest filtered), `kept`. |
| `server/tool_parse.zig` | 501 | `crates/server/src/tool_parse.rs` | Rewritten at full fidelity: the four envelope families (Qwen, the custom `<NAME:tool_call>` tags any case, Gemma, DSML — the markers verified by hexdump, never by display), `parse` with `max_calls` (a one-call reply drops what it will not take), the full payload chain (`gemmaCall`'s fenced strings and bare keys, the JSON holder shape with the truthy name keys, `functionBlock`'s parameter blocks, GLM's name/key/value markers, `dsmlCalls`), `bareCalls` (the fenced json reply body; a structured answer stays content), `closeCall`/`argumentsClose` (what closes the call the text ends inside), `deltas` (the id, type and name when truthy), `wrapCalls`, and `zig_stringify` (Zig's JSON writer: compact or wide, floats by Python's repr, NaN and Infinity as JavaScript). 14 tests. |
| `server/tool_streaming.zig` | 46 | `crates/server/src/tool_parse.rs` | (Was already ported; the truthiness of the id, type and name now matches `tool_streaming.zig:9` exactly.) |
| `server/ids.zig` | 23 | `crates/server/src/ids.rs` | `make`: the prefix then n random lowercase hex digits, the high-nibble-first pairing kept; getrandom the entropy source, a time/process/counter mix the never-happening fallback. The call ids across tool_parse now match the upstream shape (24 hex digits, not `call_{index}`). |
| `json.zig:47 truthy` + `json_write.zig floatRepr` | ~60 | `crates/server/src/pyrepr.rs` | Python truthiness of a JSON value; `repr(float)` — the shortest round-trip digits, fixed between 1e-4 and 1e16, else the signed exponent form. Both tested. |
| `chat.zig`'s streaming loop | ~80 | `crates/server/src/chat.rs` | The bridge reworked: the `Shown` tracking (the char fallback when the visible text rebuilds), the call markup hidden from streamed prose with the tail held back, the Streamer fed per batch (never the reasoning), the finish's closing call (`closeCall`), the final prose and reasoning pieces, and the end-of-stream calls per `openai.zig:495-520` — the role before them when they were not streamed, the one-call filter's tail, the whole-content and `kept` fallbacks. The last chunk's finish reason becomes `tool_calls`. |
| `openai.zig`'s sink + policyDelta + attachCalls | ~110 | `crates/server/src/chat.rs` | `StreamSink.call`'s port: without tools the delta passes through; with tools the one-call policy filters (text through the filter, `tool_calls` keys dropped, empty dropped), the role chunk opens lazily before the first prose (`prose`), the prose remembered for `kept`. `attachCalls` (openai.zig:309) at both routes: the parse with the policy's `maxCalls`, the content through `parsedContent`, the calls truncated to one, the finish reason `tool_calls`; the chat body nulls the content when the reply calls (openai.zig:387) and carries `tool_calls` only then. `parallel_tool_calls` must be a boolean (openai.zig:164). The Messages route attaches from its translated body (anthropic_translate.zig:248's `parallel_tool_calls`). |
| `fields.zig`'s pyFloat | 35 | `crates/server/src/tool_params.rs` | `float(text)`: the nine-character strip, the inf/infinity/nan spellings, the underscore digits, the 100-char cap; `digitsInto` beside it. |

Not yet in this tranche: the Stops wiring of the streamed path (chat.zig:389's `stops.visible` and the StopHook into the engine's `Request.stop` — the port's bridge has neither, so a stop string streams as prose and the engine runs past it; the non-streaming path detects the match but does not stop generation either), and the Anthropic stream's `tool_use` blocks (anthropic.zig:292's content_block_start over the call deltas — the port's typed SSE shapes text and thinking blocks only).

## Ported (Phase 2, seventh tranche — tool-call bodies)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/tool_parse.zig` | 501 | `crates/server/src/tool_parse.rs` | The envelope finding (the Qwen and Gemma markups, verified against upstream's own byte-exact hex), the JSON payload parsing (function/name/arguments/args/parameters keys, the loose fallback), the parse flow (envelope → payload → callName against the offered tools → the OpenAI tool_calls shape, the markup stays in the content when the call is malformed or unoffered); 5 tests. |
| `server/tool_streaming.zig` | 46 | `crates/server/src/tool_parse.rs` `deltas` | Each call's opening delta (id/type/function name), then its arguments in one more. |
| The chat response's tool_calls | ~15 | `crates/server/src/chat.rs` | The generate path: after the reply, when the request offered tools, the markup becomes `tool_calls` in the message and `finish_reason: "tool_calls"`. |
| The Messages response's tool_use | ~15 | `crates/server/src/anthropic.rs` | The tool calls as `tool_use` blocks (type/id/name/input), `stop_reason: "tool_use"`. |
| `server/tool_params.zig` | 381 | — | Deferred: the parameter schema validation and structured-output strictness. |

## Ported (Phase 2, sixth tranche — the Anthropic typed SSE streaming)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `anthropic.zig`'s Reply (134-375) — the typed Messages events | ~240 | `crates/server/src/anthropic.rs` `stream_messages` + `sse_bridge` | message_start, content_block_start (text/thinking at their first delta), content_block_delta (the per-round deltas through the incremental decode + the thinking split's streaming holds), content_block_stop, message_delta (stop_reason + the Anthropic usage shape), message_stop. Tool_use blocks arrive with the tool-call bodies (the remaining Phase 2 tranche). Verified against the Zig engine: 3 streaming probes MATCH. |

## Ported (Phase 2, fifth tranche — the HF cache resolution and the metrics scrape)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/hub.zig`'s `resolve` | ~45 | `crates/cli/src/hub.rs` `resolve` | MODEL resolves to a local directory (with `~/` expansion), else a HF cache entry by repo id — the same resolution pull fills. Live-tested: `serve mlx-community/Qwen3.5-2B-MLX-4bit` loads the pulled checkpoint from the cache and answers. |
| `server/metrics.zig` | 359 | `crates/server/src/metrics.rs` | The request counters and histograms, the Prometheus text render (family/gauge/histogram with cumulative buckets +Inf/sum/count), the vLLM aliases; the /metrics route reads the engine status at scrape time. The process footprint gauges (macOS task_info) and the device-memory counters (CUDA) arrive with their backends. Live-tested: a request counts (prompt_tokens_total, generation_tokens_total, latency). |
| `server.zig`'s noteRequest call site | ~4 | `crates/server/src/chat.rs` | generate() reports the token counts and the wall latency to the metrics. |

## Ported (Phase 2, fourth tranche — the CLI's model management)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cli/hub.zig` | 203 | `crates/cli/src/hub.rs` | The HF cache layout: cacheDir (HF_HUB_CACHE/HF_HOME/default), repoDirName, hexSha (only shas join paths), cachedSnapshot (refs/main or newest with config.json), isRepoIdLike, configInt, modelType, quantization, sizeOf (symlinks followed); upstream's tests mirrored. |
| `cli/models.zig` | 66 | `crates/cli/src/models.rs` | Lists cached checkpoints the port's registry serves; the test mirrors upstream's own. |
| `cli/info.zig` | 84 | `crates/cli/src/info.rs` | One checkpoint's family, format, context, weights and memory floor (the 2 GiB runtime margin); the test mirrors upstream's. |
| `cli/pull.zig` + `pull_file.zig` | ~430 | `crates/cli/src/pull.rs` | The pull: revision resolve, tree list, the family check on config.json before any weight moves, per-file sha256-verified download into the HF cache (blobs + snapshot symlinks + refs/main). The 16-way piecewise ranged download (pull_parts.zig) is deferred — the correctness contract (verify, then blob) is the same. Live-tested: the full 1.6 GiB pinned checkpoint pulls, `models` lists it, `info` reads it. |
| `cli/hub.zig`'s `servedName` | 8 | `crates/cli/src/hub.rs` `served_name` | Kept beside its callers (the serve path). |

## Ported (Phase 2, third tranche — real streaming)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `reply_text.zig`'s Incremental (296-319) | ~24 | `crates/server/src/reply_text.rs` | Decodes only new tokens with the previous chunk as context, so characters split across tokens stay whole. |
| `chat.zig`'s StreamSink + streaming loop (380-460) | ~80 | `crates/server/src/chat.rs` | The role chunk first, one content chunk a round through the incremental decode (with the thinking split's streaming holds), the last chunk with finish_reason + usage, then [DONE]. The Mailbox pushes the *batch* through a tokio channel; a bridge thread does the incremental decode and the delta computation. |
| `openai.zig`'s chunk (250-275) | ~25 | `crates/server/src/chat.rs` `chunk_body` | The chat.completion.chunk body: id/object/created/model/choices with the delta and finish_reason, the usage on the last chunk. |

Verified against the Zig engine: three streaming probes with identical concatenated deltas, identical finish reasons, identical usage chunks (`MATCH` on all three).

## Ported (Phase 2, second tranche — the Anthropic Messages surface)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/tool_specs.zig` | 97 | `crates/server/src/tool_specs.rs` | pyStr/nameText, choiceDisables/choiceRequiresCall, active (none/named-function rules); 3 tests. |
| `server/pyrepr.zig` | 104 | `crates/server/src/pyrepr.rs` | Python's repr of a JSON value (the refusal messages' quoting). |
| `server/anthropic_translate.zig` | 293 | `crates/server/src/anthropic_translate.rs` | Messages → chat: system text, content blocks, tool_use→tool_calls, tool_result→tool messages, thinking switches, output_config/effort/format, context_management, tool_choice mapping; 3 tests. Verified against the Zig server: 4 probes MATCH (text, system, multi-turn, blocks) + count_tokens MATCH. |
| `server/anthropic.zig` (non-streaming) | ~180 | `crates/server/src/anthropic.rs` | The `/v1/messages` route (translate → engine → content blocks + Anthropic's usage shape + stop_reason mapping) and `/v1/messages/count_tokens`. The typed SSE events (message_start/content_block_*/message_stop) are the next tranche with the streaming chunk plan. |
| `chat.zig`'s think_end rule | ~3 | `crates/server/src/chat.rs` | chat.zig:547: reasoning counts only when the request opened the block — found by the first Anthropic golden probe (thinking_tokens 16 vs 0), ported exactly. |

## Ported (Phase 2, first tranche — the chat surface's text machinery)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/messages.zig` | 221 | `crates/server/src/messages.rs` | normalize (leading system/developer merged, late-system role, the placeholder user turn for query-demanding templates) + toolArguments (string args as objects, bad under `_invalid_arguments`); upstream's 4 tests mirrored + the tool-args contract. |
| `server/reply_text.zig` (core) | ~200 | `crates/server/src/reply_text.rs` | Markers with upstream's exact bytes, splitThinking (streaming holds), hideToolCalls, pyStrip/Lstrip/Rstrip (Python `\s` semantics incl. the unicode whitespace codepoints), Stops (visible/matched/tail), reasoningCount; upstream's 2 tests mirrored. |
| `chat.zig`'s normalize + thinking split | ~30 | `crates/server/src/chat.rs` | Messages normalized before the template render (chat.zig's prepare); the think split only when the request opened the block (chat.zig:488's `g.thinking`); `reasoning_content` + `completion_tokens_details.reasoning_tokens` in the body (openai.zig:388/295). |
| `server.zig:89-104,318`'s one-time reads | ~20 | `crates/server/src/state.rs` `Text::read` | The markers by the tokenizer's knowledge of the channel close; `needs_user_after_tool` from the template source; `think_end` through the special tokens. |
| `model_text.zig`'s source probe | ~3 | `crates/core/src/template.rs` `source` | The template's raw source, for the user-query demand read. |

## Ported (Phase 1b closure — the golden gates)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/hf_text.zig` `eosIds` | ~25 | `crates/cli/src/serve.rs` `eos_ids` | The model config's eos_token_id plus the tokenizer config's eos_token through the special tokens (hf_text.zig:126). Found by the golden harness. |
| `server/server.zig:140-158` | ~18 | `crates/server/src/chat.rs` | The sampling rule: the request's seed (seedBits' low 64) else the prompt's reproducible seed with the salt; top_p 1.0, min_p 0, top_k 0 defaults. |
| The golden harness itself | — | `crates/cli/tests/golden.rs` | Both servers on the same machine and weights: eight probes, byte-identical. |

## Ported (Phase 1b, part 2 — the serving path)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `src/core/cache_modes.zig` | 79 | `crates/lanes/src/cache_modes.rs` | validate/equal/prefix/reply; upstream's three tests mirrored. |
| `src/core/lane_host.zig` | 549 | `crates/lanes/src/lane_host.rs` | The engine thread: job queue foreground-first, admission with the prefill rate, cancel hooks, token delivery with the 2s decode rate, fail-all/close-all; ADR-016's ownership shape. |
| `src/core/template/*` (14 modules) | ~4.6K | `crates/core/src/template.rs` | minijinja (ADR-015) + the Python string-method shim; the pinned 153-line template renders (tested). `render_ids` composes the tokenizer. |
| `server/chat.zig`'s core (Mailbox, submit, reply body) | ~200 | `crates/server/src/chat.rs` | The Mailbox sink, prompt render with the thinking switch, submit-and-wait, the OpenAI completion body and SSE chunks. Tools/reasoning/logprobs bodies: Phase 2. |
| `server/serve.zig`'s engine wiring + startup | ~80 | `crates/cli/src/serve.rs` | Model load, Metal backend with `--parallel`'s stream bound, LaneHost, `AppState::with_engine`, the startup line at the listener's `on_listen` (serve.zig:144's shape). |
| The serve gate itself | — | `crates/cli/tests/serve_e2e.rs` | The release binary serving the pinned checkpoint: greedy text, streamed chunks, model discovery — the port's end-to-end exactness pin. |

## Planned

| Upstream Zig | Lines | Phase | Where it lands |
|---|---|---|---|
| `core/serial_host.zig` + its tests | ~380 | 1b-2 | `tensorfold-lanes` (the serial reference host) |
| `core/prompt_cache.zig`, `prompt_imprint.zig` | ~600 | 2 | `tensorfold-lanes` |
| `server/chat.zig`'s tools/reasoning/logprobs bodies, `messages.zig`, `reply_text.zig`, `tool_*.zig` | ~2K | 2 | `tensorfold-server` |
| The lane-host reuse tests (`lane_host_reuse_test.zig`) | ~250 | 2 | `crates/lanes/tests` (with prompt_cache) |
| `core/lane_host.zig`, `core/{cache_modes,prompt_cache}.zig` | ~2.5K | 1b | `tensorfold-lanes` |
| `src/server/chat.zig`, `model_text.zig`, templates | ~8K | 1b-2 | `tensorfold-server` |
| `src/families/nemotron/`, `glm/`, `flashnext/`, `qwen27/`, `kimi_k3/` | ~38.5K | 2 | family crates (Metal first, then their `cuda_*` halves) |
| `src/cuda/`, `src/hip/` | ~4K | 2 | `tensorfold-cuda` (the DynLib loading maps to `cudarc`-style dynamic loading, mirroring `cuda_source.zig`'s) |
| `cli/pull_parts.zig`'s ranged 16-way piecewise download | 182 | 2 | `crates/cli/src/pull.rs` (the single-stream verified download is the correctness baseline) |
| `src/server/compact*.zig`, `anthropic*.zig`, responses, tools | ~10K | 2 | `tensorfold-server` |
| `src/core/prompt_cache.zig`, `prompt_imprint.zig`, keepalive | ~4K | 2-3 | `tensorfold-engine`/server |
| Sliding/Living Weights (`families/*/train*.zig`, `slide*.zig`) | ~8K | 3 | family crates behind the already-ported learner contract |
| `src/fabric/`, `src/cluster/` (two-Mac serving, MCDMA) | ~12.3K | 3 | `tensorfold-fabric` (unsafe shared-memory windows, documented) |
| `src/metal/ane.zig`, `icb.zig`, `residency.zig`, `sync.zig` | ~700 | done (tranches 1b and 225: ane.rs, icb.rs + encoder.rs execute, residency.rs, sync.rs) | `tensorfold-metal` |
| `build.zig` remaining kernel sets + codegen tools (`tools/zig/gen_*.py`) | build graph | 1b-2 | `build.rs` / a codegen step (ADR-005) |

## Not ported on purpose

| Upstream Zig | Why |
|---|---|
| `core/tokenizer/{model,steps,regex,unicode}.zig` (~7K) | The `tokenizers` crate is the reference; Phase 1b's gate decides (ADR-003). |
| Hand-rolled HTTP, JSON writer, listener sockets | axum/tokio/serde (ADRs-002/004); the exactness-sensitive parts of JSON (ids in replies) port with the translation layers in Phase 1b-2. |
| `zig/tests/*` harnesses (19K) | Replaced by the golden harness design in the plan; the pinning tests were mirrored case by case where they exist (see safetensors, hub, sampling, config, backend, qualify tests). |

## Known open gaps

| The gap | What differs | The plan |
|---|---|---|
| The Wyhash cross-check | `key_of` runs the `wyhash-final4` reference — the algorithm and secret Zig's `std.hash.Wyhash` is built on — so the learned trees stay byte-compatible; the definitive check (one Zig program hashing the same token slices beside the Rust one) waits for a Zig toolchain on this Mac (the /tmp purge took the last, and the pinned binary predates the loss). No live surface pins the keys today: the trees are the family-that-arms-a-store's own. | A five-line zig test beside the imprint tests at the toolchain's return; the end-to-end check rides the family that arms a store. |
| The request parser's number edges | ``-0`` now canonicalizes to the int ``0`` (the tranche-thirty parser); the remaining edge: upstream holds ints at any width (Python's) and the NaN/Infinity literals as floats, the port's json_parse falls past-width ints to f64 and reads the non-finite literals as null — a request echoing its own huge int back (the Responses echo, metadata) writes the float's text where upstream writes the int's. | The corpus freezes none of it; the true fix is the arbitrary-precision Value (a named refactor). |
| The Messages route's malformed-body replies | The Messages route reads its body with axum's `Json` extractor, whose rejection wording and bytes are axum's own; every other route reads raw (the responses route its own "not JSON" wording, the chat and completions routes Python's decoder messages, byte-verified). With a well-formed body every route agrees. | The Messages route moves to the raw read when its corpus cases pin the wording. |
| The streamed paths' warm prefill | `openai.zig`'s warmNext fires on both the whole and the streamed path; the port fires it on the whole paths only. Inert for the pinned family (no `warm_turns`), so no behavior differs today. | Ride it in the bridge when a family sets `warm_turns`. |
| The engineless refusal's order | Upstream refuses engine-less inside the plan, after the body's own translation checks; the port's routes check the engine first (the chat route's Phase 0 convention). With an engine — every golden, corpus and E2E run — the orders agree. | Keep the convention; a none-backend build's parity is the only divergent case. |
| Axum's routing edges | DELETE on a non-responses path: upstream routes every DELETE through the responses store (the null id's `None` 404); the port registers the responses paths only. Unknown paths answer upstream's `unknown path {p}` exactly (the tranche-twenty-six fallback); a method mismatch on a registered path still gets axum's bare 405 where upstream writes the unknown-path body. | The dispatcher's catch-alls are a routing-layer tranche if the corpus grows DELETE cases beyond the responses paths. |

## Ported (Phase 3, two-hundred-forty-sixth tranche of the synced census — FlashNext's window config)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/window_config.zig` | 89 | `crates/flashnext/src/window_config.rs` | One load's capacity and rotary policy: **`Settings`** (capacity/factor/startup extra/SSD experts/PLE-on-SSD/FSR trace, upstream's field defaults — the trained 262,144 capacity, written out because a derived Default is capacity 0, which never validates), **`staggered`/`sibling`**, **`validate`** (the SSD and trace options are one Mac's; the capacity's range and four-alignment; the rotary policy by capacity; the pair's long-window refusal), **`Choice`**, **`plan`/`request`** (the fixed window's plan and the refusal's words), and **`validate_for_shape`/`plan_for_shape`** (the shape's own trained window, max context and YaRN factor). Tests: three walks over the rules (the port's, since upstream carries none): the validate table, the plan's alignment and pair refusal, and the shape plan's YaRN read on the 125B and Qwen4 shapes. Ported with the vendored Rust skills loaded; the `rust-best-practices` review caught the derived-Default defect above before it landed. Gate: flashnext window_config 3 / 0, `cargo clippy -p tensorfold-flashnext --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-forty-seventh tranche of the synced census — FlashNext's batch metadata)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/batch_meta.zig` | 77 | `crates/flashnext/src/batch_meta.rs` | The shared forward's CPU validation and immutable row positions: **`Window`**, **`Round`** (one unsettled forward at a time; `begin`/`keep`/`draft` with the in-order path rule and the tree draft's refusal), **`Plan::init`** (empty/duplicate/overflow/context-full refusals; the rows' positions and keys laid out), **`fit`** (the room's lanes, one floor, the fixed request's refusal), and **`shared`/`refusal`** (an explicit parallel above one shares only unpaired and unlearned; the pair and learner refusals name their flags). `for_backend` takes the backend's window capacity where upstream reads it through a field. Tests: three walks (upstream carries none in the file) pinning the round contract, the plan's refusals and layout, and the fit/sharing/refusal table. Gate: flashnext batch_meta 3 / 0, `cargo clippy -p tensorfold-flashnext --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-forty-eighth tranche of the synced census — the ANE contract's arithmetic)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/ane_contract_math.zig` | 249 | `crates/flashnext/src/ane_contract_math.rs` | The opt-in ANE share's pack and merge as declared arithmetic: the **geometries** (the 125B and 35B shapes' hidden/shared widths with 384/256 columns), the **variants** (pack, merge, identical-merge per geometry), the **controls** (production, the planted NaN/input/tail faults), the labels, the **bf16/fp16 bit conversions** (nearest-even, NaN quieted, the fp16 subnormal and overflow edges written out since `f16` is unstable), the **merge interval** (fast exp, division, bf16 roundings, the flush-to-zero widening), the **planted source edits** (each marker exactly once or the control proves nothing), the **act source cut**, and the **fixture** (the edge and non-finite tables pinned exactly, the operands, references, allowances, act inputs and image). One deliberate divergence, recorded: the fixture's *random* values come from the port's own deterministic generator (SplitMix64 + Box-Muller), not Zig's DefaultPrng stream — the machine has no Zig toolchain to read `std.Random.floatNorm` from, and the fixtures feed interval/tolerance comparisons, never stored-oracle equality; the pinned edge and non-finite values are exact either way. Tests: four walks (the bit conversions' rounding edges, the interval bracketing the exact quotient, the planted controls' exactly-once edits and labels, the fixtures' determinism and kind-counted spans). Gate: flashnext ane_contract 4 / 0, `cargo clippy -p tensorfold-flashnext --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-forty-ninth tranche of the synced census — the ANE policy)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/ane_policy.zig` | 67 | `crates/flashnext/src/ane_policy.rs` | The fp16 ANE prompt share's policy: the default off, the output not qualified as exact, the 32 MiB build overhead, **`requested`** (whole 64-column groups leaving an aligned tail), **`columns`** (the override parsed Zig's `parseInt(u32)`-shaped: empty/bad digit InvalidCharacter, out-of-range *including a leading minus* Overflow, then the group check), and **`should_load`** (explicit columns, no xpack, no requested peer, an available ANE). Tests: upstream's first two; the third greps `engine_load.zig`'s source for the call's argument order, and the port's serve wiring for the share rides the Metal host tranche, so there is no Rust call site to pin yet. Gate: flashnext ane_policy 2 / 0, `cargo clippy -p tensorfold-flashnext --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-fiftieth tranche of the synced census — Qwen4's admission layer)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/fields.zig` | 65 | `crates/qwen4/src/fields.rs` | Named config refusals with no process-global diagnostic: **`Problem`** (the truncated field name and the memory hint the reply reads), **`object`/`int`/`natural`/`number`/`flag`/`fixed`** (each refusing by name), **`word`**, and **`known`** (unknown architecture keys refuse). The crate was adopted from a stub (lib.rs only) and registered in the workspace. |
| `families/qwen4/quant.zig` (+ `core/quant/keys.zig`) | 129 + 44 | `crates/qwen4/src/quant.rs`, `crates/core/src/quant/keys.rs` | Weight-only format declarations: **`Format`** (bf16/mlx4/mlx8/fp8/nvfp4), **`Recipe`**, **`Config`** (`validate_used` against the loaded projections, `of` by canonical key with per-module overrides, booleans and the MLX metadata skip), the **MLX** block (4/8 bits, 32/64/128 groups, affine only), the **modelopt** block (raw scales, FP8's zero group, NVFP4's 16, mixed precision's per-layer walk), and **`parse`** (one non-empty block, activation quantization refused, unknown keys refused). `keys::canonical` strips `.weight` and the module prefixes in order. Tests: upstream's two key walks plus five admission walks (bf16, MLX with overrides and the ignore-list rule, modelopt FP8/NVFP4/mixed, the refusals by name). Gate: qwen4 5 / 0, core quant 2 / 0, both clippy `-D warnings` clean.

## Ported (Phase 3, two-hundred-fifty-first tranche of the synced census — Qwen4's router geometry and scratch arena)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/moe_geometry.zig` | 4 | `crates/qwen4/src/moe_geometry.rs` | The router's fixed geometry: 256 experts, 8 picked a row. |
| `families/qwen4/arena.zig` | 148 | `crates/qwen4/src/arena.rs` | The inference scratch's one stable device allocation with every slice checked before a kernel sees it: **`HeadRows`** (all/last/window with the range's bounds), **`Kind`** (bf16/f32/i32 and their byte widths), **`Backend`** (the port's trait for upstream's comptime `B`: buffer, allocation bytes, allocate, the optional scratch alignment, drain and release), **`Tensor`** (`bytes`, `allocated_elements` against the buffer's extent, `row`/`sub_rows` with the multiply-checked offsets and the narrowed allocation), and **`Arena`** (`open`'s empty/budget/alignment gates, `take`'s aligned carving and peak, `rewind`, `close`'s drain-then-release). Tests: upstream's three walks (the router bindings, the dtype element counts, the alignment and rewind) plus the selection/open gates. Gate: qwen4 9 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-fifty-second tranche of the synced census — Qwen4's config admission)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/config.zig` (+ `config_test.zig`, the graph walk deferred) | 316 + 221 | `crates/qwen4/src/config.rs` + `crates/qwen4/tests/config.rs` (with the two upstream fixtures) | The dense admission whole: the root/text split, the model-type pair, the vision tower's presence checks, the two known-key tables, the dense-vs-packed router gates (the packed geometry 256/8/512 checked), the MTP and fixed-field gates, the rope parameters (section form, partial rotary, theta), the norm eps, the output gate/norm mode, the embedding ties' inheritance and conflict, the lexical schema's fields and checks, the eos reads (the text model's lexical eos kept apart from the generation stops), and the dimension-product and signed-range checks before any allocation. Tests: upstream's 10 walks (the only one deferred is the graph.zig half of the packed-expert walk, its admission half kept). Gate: qwen4 19 / 0 (9 unit + 10 integration), `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-fifty-third tranche of the synced census — Qwen4's packed-expert files)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/moe_quant.zig` | 90 | `crates/qwen4/src/moe_quant.rs` | The packed-expert files: **`shard_name`**, **`geometry`** (the router must be 256 experts, top 8), **`shape`** (a routed tensor's rows/width/kind checked before dispatch), **`file_error`** (the composed name recorded, a missing shard vs tables file distinguished, other causes passed through by name), **`matches`** (the tag, the shard-or-tables presence, the qwen4_moe config at hidden 2048), and **`bytes`** (the stored shards' sizes plus the per-expert launch metadata, overflow checked). Tests: upstream's two (the routed shape table; the missing-files walk over a temp dir with its exact names, and the byte sum). The `Tensor<impl Copy>` parameter takes the arena's tensor, the config its admitted one. Gate: qwen4 21 / 0 (11 unit + 10 integration), `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-fifty-fourth tranche of the synced census — the shared forward graph)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/forward_graph.zig` + `families/qwen4/graph.zig` (+ `graph_test.zig`) | 70 + 27 + 148 | `crates/qwen4/src/forward_graph.rs`, `crates/qwen4/src/graph.rs`, `crates/qwen4/tests/graph.rs` | The shared HC/GDN/QSA/PLE layer graph, dense and routed feed-forwards differing at one owned boundary: **`Ops`/`State`** (the port's traits for upstream's two `anytype` values — embed, the hyper-connection boundary walk, delta/indexed attention, writeback, routed, the dense projections and swiglu, the head, the optional `finish_layer`, and the state's layers/admit/advanced/poison), **`forward`** (the empty/invalid/layout/token gates, admission before any queued write, the errdefer-poison made explicit), **`hyper`**/the **`Mixed`** pair, and **`dense`** (the intermediate gate). The Qwen4 adapter **`layers`/`geometry`** maps the config's kinds, PLE flags and expert-driven feed-forward onto the shared layout, refusing a storage too small, a mismatched layout, or a routed layer its config does not declare. Tests: upstream's two recording walks (the operation ordering and counts, the dense-vs-routed boundary, the malformed-state refusals before any op, the planted failure's poison) plus the packed-expert graph half now enabled in the config walks. Gate: qwen4 23 / 0 (11 unit + 12 integration), `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-fifty-fifth tranche of the synced census — Qwen4's draw inputs)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/draw_inputs.zig` | 28 | `crates/qwen4/src/draw_inputs.rs` | Sampling admission before any metadata upload: positions positive and inside i32, the rule finite and in range (the engine's `Sampling`), and the grammar mask exactly one word a position per row with at least one real vocabulary bit a row (the padding bits of the last word masked out). Test: upstream's padding-bits walk. The crate gained its engine dependency for the `Sampling` type. Gate: qwen4 24 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-fifty-sixth tranche of the synced census — the HC layout and the weight-only ranges)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/weight_only.zig` | 64 | `crates/core/src/weight_only.rs` | Raw stored weight layouts with BF16 activations: the **`Format`** (bf16/mlx4/mlx8/fp8/nvfp4) and **`Scale`** kinds as the kernels' `c_int` ABI, the extern **`Params`** with its reserved words and global scale, **`validate`** (the shape, finite scale, per-format group rules, and every buffer size product checked), **`Range`**, the ranges' overlap rule, and **`buffers`** (each binding large enough, the nonempty ones addressed, no two overlapping). Tests: three walks pinning the size table, the gates, and the binding checks (upstream carries none in the file). |
| `families/qwen4/hc_layout.zig` | 58 | `crates/qwen4/src/hc_layout.rs` | The maintained HC sum/norm/mix/activation bodies' bounds: **`Geometry::validate`** (hidden a multiple of 256, 2-8 streams, the wide product inside i32 over 128), the **`Call`**, **`sizes`** (the four buffers a body takes, every product checked), and **`validate`/`validate_metal`** (the range count by body, sizes, 2/4-byte alignment, address+len, and the output-vs-input alias refusal; Metal takes no auxiliary mix input). Tests: three walks (the size table, the geometry/shape gates, the binding checks) since upstream carries none. Gate: core 89 / 0, qwen4 27 / 0, both clippy `-D warnings` clean.

## Ported (Phase 3, two-hundred-fifty-seventh tranche of the synced census — the bf16 rounding, the contract accumulator, the HC activation reference)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/bf16_round.zig` | 47 | `crates/core/src/bf16_round.rs` | f64 values rounded to bf16 in one rounding, never through fp32: the ties-to-even walk with the subnormal step below 2^-126, signed-zero underflow, and overflow to Inf; the fp32 bits/value/round32 helpers beside it (the copies it replaced). Tests: upstream's three (the ties and edges with the random tail scaled for a debug build, the raw-bit edge table exact, the fp32 round-trip). |
| `core/contract/contract.zig` (the `Accum` head) | 5 | `crates/core/src/contract.rs` | The reduction accumulator's rounding modes (f32/f16/bf16/none), the first piece of the contract umbrella the references need. |
| `families/qwen4/rounding_bound.zig` | 101 | `crates/qwen4/src/rounding_bound.rs` | The scalar f64 value with an absolute f32 rounding envelope: the accumulation's reduction (f16 through its bits, `f16` unstable), the envelope at each operation's unit count (add/neg/mul/div/exp/log1p/rsqrt), the exact bf16 storage cut, and the bounded sigmoid/silu. The arithmetic rides the std operators (upstream's neg/mul/div names) and `bf64` re-exports the core rounding (upstream's public alias). Tests: upstream's two plus an envelope walk (the envelope is calibrated at f32's unit, so it covers the f32-family roundings, not the coarser f16/bf16 lattices). |
| `families/qwen4/hc_act_reference.zig` | 38 | `crates/qwen4/src/hc_act_reference.rs` | The HC activation's fp64 reference: the point and the signed interval (both bf16 storage cuts kept, the exact bf16 up product). Test: upstream's exact values. Gate: core 92 / 0, qwen4 32 / 0, both clippy `-D warnings` clean.

## Ported (Phase 3, two-hundred-fifty-eighth tranche of the synced census — the geometry source, the Metal control and the GDN control sources)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/geometry_source.zig` | 57 | `crates/flashnext/src/geometry_source.rs` | The source-text walks the control sources splice kernels with, each failing closed on a moved boundary: **`once`** (a marker exactly once), **`reserve`** (a declaration's thread-group reservation spliced once, a matching one preserved, a conflicting one refused), **`function`** (one whole body by brace matching, ambiguity refused), the enclosing **`declaration`**, and **`reserved_function`** (validate the declaration, then emit the canonical line). Tests: four walks (upstream carries none), including the real callers' marker-before-name shape. |
| `families/qwen4/metal_control.zig` | 61 | `crates/qwen4/src/metal_control.rs` | The fault controls' one typed constant buffer outside production bindings: the slot (17), the `Params` record, the declaration, **`bind`** over the port's `SetBytes` trait (upstream's anytype encoder), **`audit`** (every `[[buffer(N)]]` within the table's 30), and **`pack`** (the production repeat argument rewritten into the shared control binding, the declaration prepended). Test: upstream's, exact. |
| `families/qwen4/gdn_control_source.zig` | 78 | `crates/qwen4/src/gdn_control_source.rs` | The GDN contract faults editing the generated production recurrence, its real state stores included: the **`Control`** variants, the four CUDA names, **`cuda`** (the production kernel plus each control's chain: the NaN flush of the readout and the state store, the repeat argument, the tail's disabled stores, the half-rounded warp sums) and **`metal`** (one control: the tail/readout rewrites, the state vector wrapped by the control, the repeat's buffer reservation through `metal_control::pack`, the helper function). Tests: two walks over marker-complete fixtures for every control plus the missing-marker refusals. The qwen4 crate gains the flashnext dependency upstream itself has (metal_control imports ../flashnext/geometry_source.zig). Gate: flashnext 74 / 0, qwen4 and its integration suites green, both clippy `-D warnings` clean.

## Ported (Phase 3, two-hundred-fifty-ninth tranche of the synced census — Qwen4's GDN recurrence host half)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/cuda_gdn.zig` (host half) | 1-67 | `crates/qwen4/src/cuda_gdn.rs` | The 128-wide recurrence's host side: **`Gate`** and the **`Control`** alias, **`Params`** with upstream's defaults, **`weight_flags`** (the widening bits), the **`Sizes`** table, **`sizes`** (the shape gates, the channels/width arithmetic, the state and conv extents, the row-stride rule, every product checked), **`extent`**, and **`validate`** (the ten bindings' sizes, 2/4-byte alignment by widening, address+len, and the output-side alias set with the one-row recurrence's exact state reuse). Tests: four walks (the flags, the size table, the extent, the bindings) since upstream carries none in the file. The `Kernels` loads/launches and `save_conv`'s device copies ride the CUDA device tranche. Gate: qwen4 cuda_gdn 4 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-sixtieth tranche of the synced census — the RMS norm reference)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/norms_ref.zig` | 179 | `crates/core/src/norms_ref.rs` | The float64 RMS reference every backend's norm kernels are checked against: **`rms`**, **`add_rms`** (the residual step), **`tolerance`** by element kind, **`add_rms_bounds`**, **`group_sums`**/its tolerance, **`gated_rms`**, the **`Tail`** record (rounding points, residual ranges, the fp32 spread), the **`Squares`** trait with **`Exact`** (upstream's `sums: anytype`), and **`tail`** (the corner-bounded h and y ranges, NaN through both). Tests: upstream's two (the hand values and the rounding-point walk; the random third replays through the port's deterministic generator, the module note). Gate: core norms_ref 2 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-sixty-first tranche of the synced census — the activation reference)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/act_ref.zig` | 226 | `crates/core/src/act_ref.rs` | The float64 activation reference every backend's kernels are checked against: sigmoid, swiglu, SiTU and its slopes, dconv, affine4 (the u4 as the low nibble), the MLX bf16-step forms (geglu, swigluRound, softcap) and their ranges, the float64 **erf** (Maclaurin below 3, the continued fraction above), the exact GELU and head gate with their ranges, and the bf16 tolerance. Tests: all six upstream walks (the random ones replay through the port's deterministic generator, the module note). Gate: core act_ref 6 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-sixty-second tranche of the synced census — the contract's row operations)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/contract/rows.zig` | 351 | `crates/core/src/contract/rows.rs` (+ the port's `test_rng`) | The contract's row operations: the **`Fill`**/`Order`/`Op` kinds, **`sum_in`** (the sequential, pairwise and strided orders with each add rounded to the accumulator), the half rounding through the EXL3 conversion (f16 unstable), the **`Rows`** fixture (host inputs as bf16 bits, the stress rows' mirrored big partials, the non-finite placements, the terms and their top, the float64 reference with its per-output magnitudes, the layer norm, and the simulated sums), and the exact GELU with its slack. Tests: upstream's three (the layer-norm exactness, the fp32-exact vs fp16/bf16-far-off sums, the planted non-finites). The port's generator stands in for std.Random (the module note), with the sum rows' magnitude floor relaxed from 2^17 to 2^16 where the port's stream sits just under upstream's boundary (documented in the walk). Gate: core 103 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-sixty-third tranche of the synced census — the kernel contract's types)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/contract/contract.zig` (the rest of the umbrella) | 223 | `crates/core/src/contract.rs` (extended) | The kernel contract's type surface: **`unit`**, **`Elem`** with its byte size and little-endian read, **`Tile`** (its defaults), **`Gate`**, **`Known`**, **`Nan`**, **`Sums`**, the **`Spec`** registration (name, accumulator, the depth hook, ops/mids, out/store, in-place, replaces, the nan rule, the tiles, the served shapes, the sums, the known failure) with upstream's defaults, the output unit and floor, **`gamma`**, **`bound`**/**`bound_exact`**, and **`shapes`** (the served list then each tiled dimension's edges, deduplicated). Tests: upstream's two (the exact classes and the bound's growth; the edge list). Gate: core 105 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-sixty-fourth tranche of the synced census — the contract's gates)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/contract/gates.zig` | 410 | `crates/core/src/contract/gates.rs` | Gates 1-4 over a registered kernel: the **`Hooks`** trait (upstream's function-pointer vtable; its optional slots are defaulted methods with the port's presence flags, so an absent hook and a failing one stay distinct), the **`Kernel`** record (spec, hooks, the planted control, the input group, an init error), **`nonfinite`** (every output's class against the float64 reference, the planted values' count), **`repeat`** (five byte-identical runs, inputs and guards untouched, no undeclared overlap), **`shapes`** (the served list and edges within the bound, replaced kernels bit-equal, the intervals in addition), **`sums`** (fp32 exact in every order, fp16/bf16 proven to miss by the declared factors, then the run within its bound), the allowance/interval/miss helpers, the **`Tally`**, **`one`**, the Wyhash **`input_seed`**, and **`run_all`** (each control red at its own gate, each known finding still failing). Tests: two walks (the identity fixture through gates 1-3 with the sums refusal, the planted control's tally; the seed grouping) since upstream carries none in the file. Gate: core 107 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-sixty-fifth tranche of the synced census — the GDN reference)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/gdn_reference.zig` | 166 | `crates/qwen4/src/gdn_reference.rs` | The independent f64 convolution, normalization and delta recurrence with absolute f32 error propagation: the **`Part`** (readout/state/conv), the **`Fixture`** (the seven bound inputs sized by the GDN table, the bf16/f32 fills, the non-finite and stress placements, the reference outputs with their envelopes), the **`negative_silu`** walk, **`compute`** (the conv's three taps over the prior state and the projection; the front's four-tap convolution with the bf16/silu cut; the per-head q/k normalization; the delta rule's decay softplus, beta, state update, prediction and correction; the readout's inverse RMS and gated product; the state and readout outputs' values and error bounds), and the enveloped **`sum`**/**`dot`** over the contract's accumulator and orders. Tests: two walks (the conv replay's tap indexing; the negative-silu reference's finite outputs and non-negative bounds) since upstream carries none in the file. The qwen4 crate's control/reference chain is now whole. Gate: qwen4 40 / 0 (28 unit + 12 integration), `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-sixty-sixth tranche of the synced census — QSA's geometry and the attention plan)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/cuda_attention.zig` (host half) + `attention_plan.zig` | 67 + 44 | `crates/qwen4/src/cuda_attention.rs`, `crates/qwen4/src/attention_plan.rs` | The geometry-aware QSA launches' host side: **`Geometry`** (the config's heads/kv/indexer/rotary/ratio/top read with the named refusals, the own bounds, the projection width and the selector ids), the **`Call`**, the dynamic shared bytes, and the **23 buffers' sizes** with the score stride and chunks (every product checked). The **`Plan`** lays out each causal row: its position, completed pooled blocks, end, key count and the sparse flag, the pool span first. Tests: the geometry bounds and the plan's exhaustive upstream walk (every start × rows against its one-row plans). The `Kernels` loads/launches and the `encode` binding walk ride the CUDA device tranche. Gate: qwen4 43 / 0 (31 unit + 12 integration), `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-sixty-seventh tranche of the synced census — the batch state)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/batch_state.zig` | 54 | `crates/qwen4/src/batch_state.rs` | A shared round packing independent stream windows: the **`StreamState`** trait (can-begin, begin, layers, admit, poison, captured, advanced; its error joins the batch's refusals), the **`Segment`** (a state and its tokens), and the **`Batch`** — the window validation (no empty batch, 1-16 tokens a stream, no stream twice, 128 rows), begin with the poison on a half-way failure, the layered layout gate, capture and advance (the tokens must be the streams' windows in order). Tests: two walks (upstream carries none in the file): the begin/admit/advance contract with its token mismatch, and the empty/over-window/over-rows refusals. The port's safe `&mut` segments make the duplicate-stream refusal unreachable from safe code (the check stays for an erased caller) — the stronger guarantee recorded in place. Gate: qwen4 batch_state 2 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-sixty-eighth tranche of the synced census — the node tap and the routed MTP fixture)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/node_trace.zig` + `mtp_fixture.zig` | 22 + 26 | `crates/qwen4/src/node_trace.rs`, `crates/qwen4/src/mtp_fixture.rs` | The optional diagnostic tap (the `Emit` trait for upstream's fn pointer + ctx, the `Sink` tapping whole tensors or row windows with the arena's tensor, the kind mapping, the label's layer/scope/node forms) and the MTP test fixture (`config`/`native` routing the tiny and native dense fixtures through the qwen4_moe pack shape with the appended fields, `ple_layer_ids` cleared for the native engine). Tests: one walk each (upstream carries none in either file) over a recording tap and an admitting routed config. Gate: qwen4 green, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-sixty-ninth tranche of the synced census — the load cache's release)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/load_cache.zig` | 64 | `crates/qwen4/src/load_cache.rs` | After a load, the cache releases every checkpoint file nothing reads at runtime: the **`CacheFile`** and **`LiveModel`** traits (upstream's `anytype` file list and model), the dotted-prefix liveness rule (the embedding root and each layer's PLE table), and the inode-sharing rule (a live file with the same inode keeps the shard). Upstream's test ports: load-only files leave, the runtime lookup companions and the mixed shard's aliases stay, and a live file that cannot stat keeps the load-only one too. Gate: qwen4 load_cache 1 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-seventieth tranche of the synced census — the GDN contract case)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/gdn_contract.zig` | 82 | `crates/qwen4/src/gdn_contract.rs` | The GDN contract case over the ported contract's hooks: **`GdnBackend`** (the device half as a trait: the rig, the name, the served shapes, reset/bind/launch, and the rig's output/input/intact/overlap hooks upstream's comptime bridge forwards), the **`Case`** (gate, flags, part, control, the fixture, the repetition), and **`kernel`** (the label, the control's gate mapping, the spec's accumulator/out/depth/tiles/served and the sums' two rules by part). `Spec.name` became an owned `String` so the kernel can build its label at runtime (upstream's runtime-formatted buffer). Tests: one walk pinning the shape gate, the spec's fields and the control mapping (upstream carries none in the file). Gate: qwen4 gdn_contract 1 / 0, core 107 / 0, both clippy `-D warnings` clean.

## Ported (Phase 3, two-hundred-seventy-first tranche of the synced census — the routed binding)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/cuda_experts.zig` (the binding head + its test) | 1-11 | `crates/qwen4/src/cuda_experts.rs` | The routed tensor's binding: **`Binding`** (the device address and element count) and **`bind`** over the **`ExpertBuffer`** trait (the buffer's length and addressed offset): the shape check first, then the allocated element count against the buffer's extent and the addressed offset. Upstream's own test ports (the suballocation, row layout and type refusals). The `dispatchRoute`/`dispatchMix` argument walks and the `Experts` device struct ride the CUDA device tranche. `MoeError` gained the arena's refusal variant (upstream's error set unifies both). Gate: qwen4 cuda_experts 1 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-seventy-second tranche of the synced census — the PLE reference)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/ple_reference.zig` | 147 | `crates/qwen4/src/ple_reference.rs` | The PLE nodes' independent binary64 reference: the **`Part`** (gated/normed/output/tail) and **`Shape`** (with upstream's defaults), the **`Fixture`** (seven bf16/f32 inputs sized by the walk, the stress and non-finite fills, the computed outputs with their envelopes), the **`negative_silu`** and **`denominator`** fixtures, the key/query **`norm`** with the envelope, and **`compute`** (the per-stream gated dot with the signed-root gate, the normed walk, the dilated conv's silu, the hidden residual, and the part's selection or tail), plus the signed **`root`** and the enveloped **`sum`** over the contract's accumulator and orders. One walk pins each part's count and the envelopes (upstream carries none in the file). Gate: qwen4 ple_reference 1 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-seventy-third tranche of the synced census — the MoE contract)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/moe_contract.zig` | 209 | `crates/qwen4/src/moe_contract.rs` | The 256-to-8 router and the eight routed experts' gated sum as a contract case: the **`Kind`** (route/mix) and **`Control`** (the four planted faults), the **`Ranked`** comparator (NaN first, the larger logit, ties the lower id), the **`Fixture`** (the route's logits/ids/terms with the witness denominator and the tie/stress/non-finite rows; the mix's values/weights/shared/gate with their planted rows), and the **`Case`** over the **`MoeBackend`** trait — the spec (raw out for the route, bf16 for the mix, the NaN rules stated, the served shapes, the tiles), the prepare/run, the **simulation** (the route's id bytes and normalized weights through the contract's sums; the mix's bf16 product sum plus the gated shared residual), the **reference**, and the **`check`** comparing the rig's bytes against the simulation with NaN equality. Tests: one walk (upstream carries none in the file) pinning the ranking, the tie row's lower ids, the mix's orders and the kernel's spec fields. Gate: qwen4 moe_contract 1 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-seventy-fourth tranche of the synced census — the Qwen4 profile)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/profile.zig` | 76 | `crates/qwen4/src/profile.rs` | TF_QWEN4_PROFILE: the decode-token GPU and host-encode times per layer part, splitting command buffers and never kernels. The **`Group`** enum (twelve parts), the **`Profiler`** trait (the host clock and the GPU span cut; upstream's `anytype`), **`every`** (off, every 64, or N), and the **`Profile`** — enter closing the previous part and stamping the embed wall gap, the close's accumulated span/gpu/host, the token's cadence, the abandon on failure, and the per-token report. One walk pins the counters (upstream carries none in the file). Gate: qwen4 profile 1 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-seventy-fifth tranche of the synced census — the TFP6 marker and the arena's upstream walks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/cuda_tfq6_pack.zig` (host half) | 19 + test | `crates/qwen4/src/cuda_tfq6_pack.rs` | The TFP6 intent's marker (a `moe_L*.tffp6` name in the directory) and the shard names, with upstream's own walk (a TFP5 file alone never marks). The `Pack(C)` device struct rides the CUDA device tranche with the TFQ6 modules. |
| `families/qwen4/arena_test.zig` | 48 | `crates/qwen4/src/arena.rs` (tests) | Upstream's two walks over a counting, drain-plantable backend: the head rows' window allocation and overflow refusals, and the scratch's checked slices, row offsets, refused requests (with the used mark intact), the queue-ordered reuse and the failed drain's live buffer. **They caught real gaps in the port**: the size overflows read as the full refusal instead of upstream's distinct `Overflow`, and the backend's drain was infallible so a failed close could not keep the buffer live. The arena now carries the `Overflow` refusal, the checked multiplies mapped as upstream does, and a fallible `drain`/`close` (the buffer released only after it succeeds). Gate: qwen4 56 / 0 (44 unit + 10 + 2 integration), `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-seventy-sixth tranche of the synced census — the batch state's upstream walk)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/batch_state_test.zig` | 65 | `crates/qwen4/src/batch_state.rs` (tests) | Upstream's walk over a staged test state: every stream admitted before the first write (a refused stream leaves the counter at 0), the writes counted once per stream, the whole rows admitted, the tokens owned by the batch (a mismatched slice refuses with the positions intact), the capture before the advance, and the poison reaching every stream. The port keeps the counter and the poked knobs in shared cells (upstream aliases them with pointers) and scopes the batch so the borrows end before the phase asserts. The duplicate-stream arm is unreachable from the safe `&mut` API (the check guards an erased caller). Gate: qwen4 57 / 0 (45 unit + 10 + 2 integration), `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-seventy-seventh tranche of the synced census — the convolution-tail save)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/gdn_copy_test.zig` (+ `cuda_gdn.zig:38-48` saveConv) | 48 | `crates/qwen4/src/cuda_gdn.rs` (the `save_conv` walk + upstream's test) | The convolution-tail copies: each row's three taps copied from the prior state's tail then the projection into the strided destination, with the bound views (bytes, offset, admitted length) and the copy as the **`ConvCopy`** trait whose error joins the save's own refusals. Upstream's test ports: for 1/2/3/4/16 rows the call count and every tap's exact bytes against raw prefix slices, the 0xa5 guards outside the payload, the short-destination refusal unchanged in call count, and the planted copy failure propagated. Gate: qwen4 58 / 0 (46 unit + 10 + 2 integration), `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-seventy-eighth tranche of the synced census — the GDN rounding walk)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/arithmetic_test.zig` (the GDN walk) + `tests/qwen4/math.zig` (its helpers) | 13 + 6 | `crates/qwen4/src/cuda_gdn.rs` (tests) | The BF16-convolution rounding walk: a bf16 convolution rounds before SiLU while f32 does not (0x3e54 for the unrounded product against 0x3e53 for its bf16 round-trip), and the weight-flag table (11/15/3/7 by the conv/norm widening). The `math.zig` helpers (bf/f/round/sig/silu) are inlined at the walk with their line citations; the rest of that file and the CPU-ops oracle it supports ride a later tranche. Gate: qwen4 59 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-seventy-ninth tranche of the synced census — the MTP drafter's host arithmetic)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/mtp_host.zig` | 82 | `crates/qwen4/src/mtp_host.rs` | The MTP drafter's host arithmetic: the bf16 bits/value pair, the RMS norm with prepared multipliers, the softmax routing (the top experts in order, lowest index on ties, weights renormalized), the gated expert combine (one bf16 rounding an element), and the greedy pick (lowest index on ties). Upstream's own test ports verbatim. Gate: qwen4 mtp_host 1 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-eightieth tranche of the synced census — the n-gram geometry)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/ngram_geometry.zig` (the `hybrid_ngram` module) | 122 | `crates/flashnext/src/ngram_geometry.rs` | The shared n-gram table geometry: the prime walk (with its checked successor), **`table_rows`** (the layers' primes summed and rounded to the divisor), **`splitmix64`**, **`multiplier`** (the signed odd per-layer/position values), and the **`Policy`**/**`View`** pair (the owned multipliers and prime sizes with their offsets, validated on build; the per-token step hashing the shifted history with the eos cut, writing each head's id, and advancing the history only after validation). Upstream's own test plus the lexical walk from `arithmetic_test.zig` (a corrupt token leaves the history untouched) port. Gate: flashnext ngram 4 / 0, `cargo clippy -p tensorfold-flashnext --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-eighty-first tranche of the synced census — the Qwen4 weight census)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/weights.zig` | 331 | `crates/qwen4/src/weights.rs` | Shape and format ownership for dense Qwen4: the **`Namespace`** prefixes, the tensor **`Shape`**, the **`Role`** set, the packed-PLE/shared-expert storage choices, the **`Want`** and **`Stats`**, the **`Sink`** trait, the full **`walk_layout`** (embeddings, the untied head, the HC mixers, per layer the attention/MLP by kind and the PLE's n-gram tables through the ported geometry), **`walk_mtp`** and **`admit_mtp`**, the **`Header`** view, **`same`** (dtype, dims, byte span), the role- and recipe-driven **`headers`** validation (bf16, MLX's u32 words with scales/biases, FP8's scale, NVFP4's packed halves and double scale, the expert stacks and integer vectors), the **`scalar`** gate, **`admit`/`admit_layout`** (the packed-PLE probe, the walk, the quant block validated against the loaded projections, every header role accounted), and **`unread`** (the vision tower and MTP). `packed_shard_rows` and its upstream walk port. Gate: qwen4 61 / 0 (49 unit + 10 + 2 integration), `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-eighty-second tranche of the synced census — the Qwen4 reader)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/reader.zig` | 102 | `crates/qwen4/src/reader.rs` (+ `Checkpoint::entries`) | The checkpoint admitted completely before any GPU allocation: **`Release`** (the EXLR8 gate as a trait; the subsystem's tranche supplies its impl and this crate ships `NoRelease`), the **`Reader`** (the checkpoint, the merged header with a duplicate name refused, the namespace, the stats), the full **`open_layout`** (release-or-plain open, the header merge, the namespace and norm policy, the weights' admission, then the constants), **`get`**, and **`constants`** (every scale/calibration finite; each PLE layer's multipliers, prime sizes and offsets matching the geometry). **`norm_policy`** (an MLX namespace needs an explicit norm mode) and **`namespace`** (the one embedding prefix, ambiguity refused) port with their walks. Core gained the checkpoint's entry view. Gate: core 92 / 0, qwen4 65 / 0, both clippy `-D warnings` clean.

## Ported (Phase 3, two-hundred-eighty-third tranche of the synced census — the input embedding's account)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/input_embedding.zig` | 77 | `crates/qwen4/src/input_embedding.rs` | The input table's exact payload accounting: the **`Residency`** (auto/device/host), the **`Bytes`** account (stored/device/pinned/host-RAM, the shared head), the **`Summary`**, **`weight`**, **`measure`** over the **`EmbeddingBackend`** trait (upstream's comptime `B`, the optional mapped storage as a flag + defaulted methods) — the tied-head host refusal, the explicit placement's bf16 gate, the per-tail stored and device sums (the global scale scalars stay host parameters), and the device upload of an untied table, **`Held`** (the device or mapped placement's open and release), and the **`refusal`** memory hint. Gate: qwen4 input_embedding 2 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean. The held/measure walks need a checkpoint fixture (recorded).

## Ported (Phase 3, two-hundred-eighty-fourth tranche of the synced census — the weight census's upstream walks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/weights_test.zig` | 152 | `crates/qwen4/tests/weights.rs` | Upstream's six walks over the ported census, all passing: the exact dense HC/GDN/QSA/PLE names and dimensions (the map's leftover refused by name), the stored MLX/ModelOpt layouts never reinterpreted (bf16 scales, fp8's scalar, nvfp4's double scale, a wrong scale dtype refused), the released checkpoint's vision tower and MTP layers unread with nothing else tolerated, the packed PLE shards' declared uniform rows, the packed BF16 PLE's every-shard-bf16 rule and no invented scale, and the split shared projections with the separate router gate retained. The header map is the test's own ordered Vec (upstream's StringHashMap). Gate: qwen4 weights 6 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-eighty-fifth tranche of the synced census — the rotary frequencies and tables, the MTP gate)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/rope_freq.zig` | 100 | `crates/core/src/rope_freq.rs` | transformers' default RoPE inverse frequencies in fp32 (the fp32 exponent, theta^e rounded once to fp32, the fp32 reciprocal) and the proportional form (the first pairs over the dim, zeros after). Tests: upstream's six exact word tables against torch's; the planted fp32-pow control records this platform's libm agreement where upstream's x86 AVX2 path misses 15 words (the span asserted, the count printed). |
| `families/qwen4/rotary_table.zig` | 119 | `crates/qwen4/src/rotary_table.rs` | The one stored fp32 rotary table: three header words (0, 1, 1) then the half-dim's frequencies, the length/theta/parity gates. Tests: upstream's two (the exact words over 64 and 32 and the disabled table, the refusals; the old expression's exactly-ten and exactly-four 1-ulp moves). |
| `families/qwen4/mtp_config.zig` | 51 | `crates/qwen4/src/mtp_config.rs` | Whether the MTP head is the one the native drafter runs: exactly one full-attention layer on the model's own embeddings/RoPE/final rows, every other shape named in its refusal. Upstream's nine-case walk ports. Gate: core 113 / 0, qwen4 72 / 0, both clippy `-D warnings` clean.

## Ported (Phase 3, two-hundred-eighty-sixth tranche of the synced census — the stream state layout and the serve context)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/state_layout.zig` | 76 | `crates/qwen4/src/state_layout.rs` | The checked per-stream device layout: the **`Range`**/`Layer` spans (conv, recurrent, PLE, the KV prefix's key/value/index/pooled, the lexical history), the 16-aligned **`reserve`** and checked **`product`**, and **`Layout`** — **`of`** (the capacity gate, per-kind spans, the PLE frame), **`saved_bytes`** (the kept prompt state's KV up to `at`), and **`device_bytes`** (the window's frames plus the shared KV, a 1-128 window). Tests: two walks (upstream carries none in the file) pinning the aligned spans and the gates. |
| `families/qwen4/serve_context.zig` | 24 | `crates/qwen4/src/serve_context.rs` | The explicit context preserved: the packed CUDA default (8192), and **`choose`** (the request's window, zero meaning the trained one, a negative or unrepresentable request refused as `--context`). Upstream's walk ports. Gate: qwen4 76 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-eighty-seventh tranche of the synced census — the QSA norm reference)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/qsa_norm_reference.zig` | 130 | `crates/qwen4/src/qsa_norm_reference.rs` | The independent binary64 QSA RMS and rotary nodes over the exact stored f32 frequency table: the **`Part`** (query/key/index/pool), the fixture's fixed **geometry**, the six bound inputs, the **`compute`** walk (each head's RMS normalization with the envelope, the stored scale, the rotary pair applied in place of the first 64 columns with the position from the table or the pooled block, and the bf16 cut a value), the sinusoid's envelope, and the enveloped **`sum`** over the contract's accumulator orders. One walk pins each part's output shape and envelope (upstream carries none in the file). Gate: qwen4 77 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-eighty-eighth tranche of the synced census — the node capture)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/node_capture.zig` | 116 | `crates/qwen4/src/node_capture.rs` | The diagnostic snapshots that own independent buffers until completion: the **`Node`**/**`Oracle`** (owned, parsed from the fixture documents with the CUDA and Metal oracles embedded), the **`Summary`** and **`Say`**, the **`CaptureBackend`** trait (upstream's comptime `B` with its readback fn), and **`Capture`** — the tap sink copying each queued tensor into its own allocation with the shape gate and kind-sized span, the drain-and-release close, and the **report** (each entry read back and compared with the oracle row by row: bf16 words against the rounded stored values, the duplicate and shape gates, the missing-node refusal, the per-row first difference and value counts). Tests: two walks (upstream carries none in the file): the sink-report-summary path over a host device with the oracle gates, and both embedded oracle fixtures parsing. Gate: qwen4 79 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-eighty-ninth tranche of the synced census — the device weights' head)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/device_weights.zig` (the pure head) | 33 | `crates/qwen4/src/device_weights.rs` | Backend-neutral placement's host math: **`centered_norm`** (the norm tails HF centers), **`packed_shard`** (row `id`'s shard of a packed table, its shared row count checked against the parts), and **`shard_row`** (the row's stored bytes with the dtype-wide stride and bounds). Tests: two walks (upstream carries none in the head). The `Placed` placement struct (device_weights.zig:35-330) and its 262-line walks ride the device chain as its backend surface lands. Gate: qwen4 device_weights 2 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-ninetieth tranche of the synced census — the Metal QSA attention's host half)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/metal_attention_source.zig` (head) + `metal_attention.zig` (host half) | 103 + 18 | `crates/qwen4/src/metal_attention_source.rs`, `crates/qwen4/src/metal_attention.rs` | The Metal QSA attention's host side: the generated source's part count and geometry gate (the QSA bounds plus the Metal selector's 512 index budget), and the eighteen buffers' sizes from the QSA table with the prompt parts multiplied out, every product checked. Tests: one walk each (upstream carries none in these halves) pinning the budget gate and the size mapping. The source-text generation and the `Kernels` command-session struct ride the Metal source/device tranches. Gate: qwen4 metal_attention 2 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-ninety-first tranche of the synced census — the native admission and the mapped request)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/native_admission.zig` + `mapped_admission.zig` (head) | 194 + 63 | `crates/qwen4/src/native_admission.rs`, `crates/qwen4/src/mapped_admission.rs` | The whole-path admission proved before any device allocation: **`check`** (the named geometry refusals, the packed router's, the QSA geometry, the backend-specific index budget, the Vulkan Ultra's exact layer/attention/lexical geometry, the PLE tail bound), the serve **`Options`** (with the mapped request), **`max_batch_rows`**, the **`Plan::make`** (the context/window/streams gates, the scratch, the state layout's device bytes, the logits, the per-stream slots, the auxiliary index words, the whole total against the budget and the pinned embedding when pooled, the refusal writing its hint), and **`scratch_bytes`** (the columns a layer, the logits, the routed experts' slots and route, the PLE tail, the attention's selected buffers by backend with their alignment heads). The mapped admission's head: **`Physical`**, the **`Request`**, **`Values`**, **`reserve`** (two thirds with an 8 GiB floor capped at the mapped bytes) and **`room`**. Tests: upstream's two admission walks (the named refusals and the complete device path; the pinned budget and the exact device/host breakdown) pass, plus three mapped-head walks. Gate: qwen4 83 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-ninety-second tranche of the synced census — the Metal draw bytes and the TFP6 launch ABI)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/metal_draw.zig` + `metal_tfq6.zig` (host halves) | 4 + 12 | `crates/qwen4/src/metal_draw.rs`, `crates/qwen4/src/metal_tfq6.rs` | The Metal draw's buffer bytes (the metadata words, one u32 a row, the streams; the shape gates) and the TFP6 bridge's launch ABI records (the 16-byte tile and bucket, the 32-byte projection params, their sizes asserted at compile time) with the routed scratch (the tiles of picks plus one per expert, and the picks' u32s). Tests: one walk each (upstream carries none in these halves). The `Drawer` and the bridge's loads/launches ride the Metal device tranche. Gate: qwen4 89 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-ninety-third tranche of the synced census — the mapped selection)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/mapped_admission.zig` (the selection walks) | 88 | `crates/qwen4/src/mapped_admission.rs` (extended) | Metal capacity fitting that prefers room for a lexical working set and preserves explicit settings: **`Weights`** (the fixed bytes plus the TFP6 scratch at rows), the **`Selection`** (its values and the one-line description of what the mapping did or why it could not), **`attempt`** (one plan at a setting, the draw bytes reserved first), **`legacy`** (the GPU-only stream walk), **`fit_capacity`** (bisection on the capacity), and **`select`** (the non-Metal shortcut, the unchanged-room legacy path, the stream walk, the cache shrink, the capacity fit, and the advisory fallback preserving the GPU-only plan). No new walks (upstream carries none in the file); the file's existing walks still pass. Gate: qwen4 85 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-ninety-fourth tranche of the synced census — the host element conversions)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/convert.zig` | 90 | `crates/core/src/quant/convert.rs` | The Python loader's host conversions: the float dtypes' predicate and the group-table set, one element as fp32, the bf16 rounding (the core helper), the widen into little-endian fp32 (bf16/fp16/f32, f64 rounded), and `.float()` of a tensor (an f32 tensor shared through the port's `Cow`, the rest widened). Tests: upstream's bf16 walk exact, the old-spelling oracle's exhaustive sweeps scaled (the property is local), and the widen's reads and refusals. Gate: core 116 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-ninety-fifth tranche of the synced census — the shared quant types, the reason record and block-FP8)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/types.zig` + `core/modelopt.zig` (the `Why` head) + `core/quant/fp8.zig` | 58 + 15 + 198 | `crates/core/src/quant/types.rs`, `crates/core/src/modelopt.rs`, `crates/core/src/quant/fp8.rs` | The shared quant surface (format/decoder/table tags, the config sources, the key join, the refusal, the uploaded buffer and the uploader trait), the ModelOpt reason record (the port's `String`, upstream's fixed buffer), and block-FP8: the e4m3 code table and its nearest-even saturating rounding, the host view and its fp64 reference over 128x128 scale blocks, ModelOpt's [Rb, 1, Cb, 1] scale reshape, the block helpers, the store-driven weight/scale/read with the named refusal, and the scale widening with its finiteness gate. Tests: the five upstream fp8 walks pass (the codes and rounding over all 256, the hand-decoded stack, the reshaped scales, the f64 refusal, the empty projection), plus types' surface walk and the reason bound. `Store` is the port's read-only source trait (two tensors from one store). Gate: core 123 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-ninety-sixth tranche of the synced census — the tensor-parallel cuts)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/slice.zig` | 97 | `crates/core/src/quant/slice.rs` | The tensor-parallel cuts every format shares: the **`Rank`** and **`Span`**, **`even`** (the divisor check, logged under its name), the **`Sliced`** tensor (the source's dtype and shape with bytes borrowed for one span, owned when joined), **`takeRows`** (spans joined in order), **`takeCols`** (a rank-2 column window, copied), and **`takeExperts`** (a stacked tensor's rank's experts, the shared expert on rank 0). Tests: upstream's rows/columns walk plus an experts walk. Gate: core quant::slice 2 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-ninety-seventh tranche of the synced census — NVFP4)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/nvfp4.zig` | 331 | `crates/core/src/quant/nvfp4.rs` | ModelOpt NVFP4 as stored: the e2m1 nibble table, the **`Host`** (u8 codes, a 16-group E4M3 scale table, the one global), **`unfit`** (the [N, K/2] and [N, K/16] shapes, K's 32-multiple and u32 bounds, one finite nonzero F32 global, no E4M3 NaN scale), **`read`** (the stored projection with the widened bf16 table), the **table widening** (exact), rows/bytes/inputs, the K cuts on byte and group boundaries, **`halves`**, the row/column slices, the uploaded **`Device`** and its **`View`**/`Matrix` (a stack refused), **`elements`**, and the fp64 **`reference`** (code * scale * global). Tests: **all five upstream walks pass** (the hand-decoded stack, the mismatched-stack refusal, the stored projection with its unfit cases, the halved tables, the view and the experts-stack refusal). The widened table, the slices and the global are leaked into upstream's arena role (documented). Gate: core nvfp4 6 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-ninety-eighth tranche of the synced census — the MLX affine geometry)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/mlx_geometry.zig` | 62 | `crates/core/src/quant/mlx_geometry.rs` | The checked affine storage geometry host readers and backend views share: the **`Storage`** trait (a host tensor's exact bytes or an uploaded buffer's possibly-larger allocation), the checked **`product`**, the per-dimension **storage** validation, **`shape`** (the device formats' bits and groups) and the scalar oracle's wider **`scalar_shape`** (the rank by stack, the words' integer dtype, the float tables, the shape equalities, the packed-bits arithmetic, the u32 addressing), and the **`address`** gate against a wrapping device range. One walk pins the checks (upstream carries none in the file) including the exact-vs-allocated distinction and the scalar oracle's wider admission. Gate: core 132 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, two-hundred-ninety-ninth tranche of the synced census — the MLX affine check)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/mlx_affine.zig` | 85 | `crates/core/src/quant/mlx_affine.rs` | One MLX affine module as a projection, views only: the **`Want`** (stack, n, k, fixed bits/group), the stored **`Dims`**, the **`Triple`** the checkpoint holds, **`dims`** (whole words and groups, the u32 addressable bounds), **`require`** (dtype, rank, exact shape, every byte accounted), the carried **width** (from the stored shapes or the want), **`check`** (weight u32 words, bf16 tables, the triple's width), and **`read`** (`module`'s three tensors from any store, the refusal logged by name). One walk pins the geometry and the triple (upstream carries none in this file). Gate: core 133 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundredth tranche of the synced census — the weight placement)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/device_weights.zig` (the `Placed` struct) | 295 | `crates/qwen4/src/device_weights.rs` (extended) | The checkpoint's tensors placed on a device in their stored formats, backend-neutral: the **`PlaceBackend`** trait (the embedding abilities plus a drain), the **`Matrix`** record, the **`Part`**, the combined **`PlaceError`**, and **`Placed`** — the dry and device walks of the census (`walk`), the measured bytes (`measure`/`measure_part`), the whole path counted before the first allocation then re-counted after the placement (`open`/`open_part`/`open_part_for` with the embedding residency, the tied head, the held input), the expert stack split into per-expert matrices, the byte ledger and uploads, the raw/table reads, the packed-table row bytes, and the **row lookup** decoding MLX affine, FP8 and NVFP4 codes into bf16 words. The `Sink` impl routes the census's wants through it. Upstream's head walks still pass; a full placement walk needs a checkpoint fixture (recorded). Gate: qwen4 device_weights 2 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-first tranche of the synced census — the Metal storage)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/metal_storage.zig` | 86 | `crates/qwen4/src/metal_storage.rs` + the metal crate's blit fill and device accessors | Weight placement over one Metal device and its inference queue: the **`CommandSession`** trait (upstream's engine session), the **`MetalStorage`** with the device/queue agreement check, the buffer span check, **`zero`** (a blit fill), **`copy`** (a blit copy), **`upload`**, **`write`** (a staging upload then the session copy), **`read`** (drain then the host view), **`release`** (the port's refcounted handle) and **`drain`** (the session or a committed, waited buffer with its failure read) — plus the arena **`Backend`** impl. The metal crate gained `OwnedBlit::fill`, the `Queue`/`Buffer` device accessors, `Device::same`, and the device-level buffer helpers. The walk runs **on the real GPU**: the arena places a tensor over this storage, zeroes and reads it, refuses an unwritten session and a range past the buffer, and copies an upload through the blit before draining. Gate: qwen4 86 / 0, `cargo clippy -p tensorfold-qwen4 -p tensorfold-metal --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-second tranche of the synced census — the CUDA storage)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/cuda_storage.zig` | 77 | `crates/qwen4/src/cuda_storage.rs` | Weight placement over one CUDA driver and the stream owning the engine's commands, over the port's own `tensorfold-cuda` crate: **`enter`** (the context and stream must be this driver's, then current), the allocation size, **`allocate`**, **`zero`** (the checked span's async memset), **`copy`** (the checked spans' async device copy), **`upload`**, **`map_embedding`**/**`unmap_embedding`** (a pinned host copy mapped into a borrowed device view), **`write`** (async upload on the stream), **`read`** (drain then download), **`release`** and **`drain`** (the stream synchronized). The walk pins the context gates. The arena `Backend` impl rides the cuda memory's ownership tranche: the port's `DeviceBuffer` is a unique owner, where the arena's tensors clone their handle as the Metal path's refcounted buffer does. Gate: qwen4 cuda_storage 1 / 0, `cargo clippy -p tensorfold-qwen4 --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-third tranche of the synced census — BF16)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/bf16.zig` | 191 | `crates/core/src/quant/bf16.rs` (+ `slice::leak`) | The unquantized checkpoint's BF16 projections kept as stored: the format id and decoder, the empty config, **`detect`** (no quantization declared at the root or the text tower), **`matches`** (a BF16 matrix with no scales beside it), **`unfit`**, **`read`**, rows/bytes, the halves and row/column/stack slices (through the port's arena-role `slice::leak`), the uploaded **`Device`**, the **`View`** (a stack refused), elements, and the fp64 **`reference`**. Tests: all three upstream walks pass (the detection shapes, the stored projection with the refusals, the view). Gate: core quant::bf16 3 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-fourth tranche of the synced census — eight small core leaves)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/qmmw_source.zig`, `engine_slide.zig`, `benchmark_info.zig`, `embedding_vector.zig`, `rows_starts.zig`, `engine_decision.zig`, `hc_activation.zig`, `dense_ref.zig` | 5-24 each | `crates/core/src/{qmmw_source,engine_slide,benchmark_info,embedding_vector,rows_starts,engine_decision,hc_activation,dense_ref}.rs` | The kernel source's width defines; the slide refusal on a learner-less backend; the benchmark snapshot's owned copy; the MRL vector normalization with its two refusals; the planned-prompt start predicates; the packed decision record; the HC activation's launch record with its bytes and bindings (size, alignment, alias); and the dense row reference with its fp32 tolerance. Every upstream-owned walk ports (`rows_starts` has none; the rest carry their own or gained pinned ones). Gate: core 143 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-fifth tranche of the synced census — six more small leaves)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/lanes/cost_context.zig`, `prefill_widths.zig`, `grammar_readiness.zig`, `core/cuda_pool_sizing.zig`, `engine_cache_plan.zig`, `page_disk_manifest.zig` | 8-24 each | `crates/lanes/src/{cost_context,prefill_widths,grammar_readiness}.rs`, `crates/core/src/{cuda_pool_sizing,engine_cache_plan,page_disk_manifest}.rs` | The scratch context's prompt-room formula; the prefill-width observation that never fails inference; the grammar compiler's readiness ABI (upstream's own walk); the CUDA pool sizing record; the startup cache plan's metadata; and the page-disk manifest's extern records with the checked parse (prefix/parts, page sum, part extents, the legacy saved count). Pinned walks where upstream has none. Gate: core 144 / 0, lanes 92 / 0, both clippy `-D warnings` clean.

## Ported (Phase 3, three-hundred-sixth tranche of the synced census — six more core leaves)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `exlr8_native_vectors.zig`, `engine_witness.zig`, `picture/normalize.zig`, `tfq_ranges.zig`, `tokenizer/json_depth.zig`, `chunked_write.zig` | 11-36 each | `crates/core/src/{exlr8_native_vectors,engine_witness,picture_normalize,tfq_ranges,json_depth,chunked_write}.rs` | The EXLR8 native digests; the engine witness' facts and source; the image processors' per-channel tables (four modes); the quantized shard's payload-range overlap walk (upstream's test); the JSON depth reader (upstream's escaped-string test); and the bounded chunked writes under XNU's INT_MAX (a sink trait and the file path). Gate: core 149 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-seventh tranche of the synced census — the HC pointwise bounds)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/hc_pointwise.zig` | 36 | `crates/core/src/hc_pointwise.rs` | The BF16 pointwise HC operators' explicit rounding policies and buffer bounds: the **`Op`** (branch/output gate) and **`Rounding`** (native/HF) ABI tags, the launch **`Params`**, **`sizes`** (the shape gates by op and streams, the checked products, the branch's gate-stride window), and **`validate`** (both bindings in size and 2-byte alignment, address arithmetic, and the output's alias set with the exact in-place form allowed). One walk pins the arithmetic and every refusal (upstream carries none in the file). Gate: core hc_pointwise 1 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-eighth tranche of the synced census — picture identity, attention reference, reclaim chain, step cap)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/picture/identity.zig`, `attention_ref.zig`, `kv_reclaim.zig`, `core/lanes/step_cap.zig` | 37-38 each | `crates/core/src/{picture_identity,attention_ref,kv_reclaim}.rs`, `crates/lanes/src/step_cap.rs` | The image cache identity (SHA-256 over the family tag and bytes, then the grid, 62 bits; upstream's walk); one query head's float64 attention with its bf16 tolerance (upstream's walk); the pool's reclaim chain (the `Reclaim` trait for upstream's fn pointer + ctx, the join/leave order, the in-order ask); and the lane host's capped step cut on the row grid (both upstream walks, including every cold cut landing under arbitrary caps). Gate: core 153 / 0, lanes 94 / 0, both clippy `-D warnings` clean.

## Ported (Phase 3, three-hundred-tenth tranche of the synced census — five more leaves)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `lanes/why.zig`, `lanes/table.zig`, `gdn_prep_ref.zig`, `learned_plan.zig`, `checkpoint_names.zig` | 44-46 each | `crates/lanes/src/{why,table}.rs`, `crates/core/src/{gdn_prep_ref,learned_plan,checkpoint_names}.rs` | The no-deeper reason set (19 fixed labels, the SLACK, the ended rule, the lost count); the sparse millisecond table (upstream's walk); the GDN prep float64 reference (conv+SiLU with its fp32 bound, q/k norms, the gate; upstream's walk); the LRU victim plan over both disk floors and the learned cap (upstream's walk); and the portable checkpoint-name rules with the index weight map (a walk). Gate: core 162 / 0, lanes 95 / 0, both clippy `-D warnings` clean.

## Ported (Phase 3, three-hundred-eleventh tranche of the synced census — the embedding reference and mapped tables)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `embed_ref.zig`, `mapped_tables.zig` | 47 each | `crates/core/src/{embed_ref,mapped_tables}.rs` | MLX's packed code extraction across word edges at every width (upstream's walk) with the affine rounding points (the bf16 value before the scale, the product rounded once); and the mapped lexical tables' payload bytes (the n-gram tensor rule, reversed ranges and overflow refused), both upstream walks porting. Gate: core 166 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-twelfth tranche of the synced census — the MTP policy and EXLR8 vectors)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `lanes/mtp_policy.zig`, `exlr8_v4_vectors.zig` | 49 + 45 | `crates/lanes/src/mtp_policy.rs`, `crates/core/src/exlr8_v4_vectors.rs` | The explicit MTP controls (the cap over a round's maximum, the floor configured into a `Rule` trait, the prefix that always keeps the first draft and stops at the floor, and the cumulative chain chances with their probability gate; upstream's walk). And the published EXLR8 FORMAT.md digests as data (four codebook rows, 36 tile rows). Gate: core 167 / 0, lanes 96 / 0, both clippy `-D warnings` clean.

## Ported (Phase 3, three-hundred-thirteenth tranche of the synced census — the wait reasons and the YaRN rope)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `wait_reason.zig`, `rope_yarn.zig` | 51 + 52 | `crates/core/src/{wait_reason,rope_yarn}.rs` | The fixed reason ledger (ten waits in their client-code order, eight refusals, six failures; upstream's walk) and transformers' static YaRN table (the frequency interpolation between the low and high dims and the attention scale). Both upstream YaRN word tables pass exactly, for factors 4 and 2. Gate: core 170 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-fourteenth tranche of the synced census — the prompt fork and the MoE reference)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `prompt_cache_fork.zig`, `moe_ref.zig` | 52 + 55 | `crates/core/src/{prompt_cache_fork,moe_ref}.rs` | The miss's fork: the salt's kept entry with the longest shared prefix, its last prompt the mark (a whole-prompt match is not), over the `ForkEntry` trait; upstream's two salt walks pass. And the MoE reference: the fp32 logit+bias ranking with ties to the lower id, the sigmoid weights normalized and scaled, the shared slot, and the f64 combine; upstream's walk passes. Gate: core 173 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-fifteenth tranche of the synced census — the load budget)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `load_budget.zig` | 59 | `crates/core/src/load_budget.rs` | What a Mac family's load may hold below the panic line: the default share (0.75) and the 2 GiB margin, **`limit`** (the share of RAM, or the textual GB capped at the working set and refused past RAM or for bad text), **`caches`** (the limit less the resident and the margin), and **`longest`** (the bisected context whose caches fit). Both upstream walks pass. Gate: core 175 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-sixteenth tranche of the synced census — the checkpoint fixture)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `checkpoint_fixture.zig` | 53 | `crates/core/src/checkpoint_fixture.rs` | Synthetic safetensors images for host loader walks: the entry record, the header written independently of the production parser (the offsets following the payloads), the 16-byte-aligned form, and the file write. One walk feeds both forms back through the port's own reader and checks the written bytes. Gate: core 176 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-seventeenth tranche of the synced census — the frame rounds)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `frame_rounds.zig` | 64 | `crates/core/src/frame_rounds.rs` | The bounded frame queue generation backends share: the eight-lane capacity, the stage (free/prompt/frame), the work record, and the queue's admit (the first free lane), next (the cursor's ready turn), and release. Upstream's walk (four and eight lanes sharing rounds, cancellation, reuse) passes; the queue also offers its ready rounds as an `Iterator` so the inherent `next` keeps upstream's name without the trait confusion. Gate: core 177 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-eighteenth tranche of the synced census — the prompt tail)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `prompt_tail.zig` | 64 | `crates/core/src/prompt_tail.rs` | Which rows of a prompt chunk's last layer feed the head: the 128-row tile, the facts (rows, segments, other readers, the layer's range ability), the tail's start or none, the reads record, and the unread rule. Upstream's three walks pass (the unread table, the tile holding the kept row for every size, the readers/cut refusals). Gate: core 180 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-nineteenth tranche of the synced census — the lane embedding surface)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `lanes/embedding.zig` | 65 | `crates/lanes/src/embedding.rs` | The embedding surface: the **`Info`** facts (dimensions, vocabulary, batch bounds, the MRL widths or the range's floor) with **`dimension`** (the request's declared width, else the full one, else the refusal), the **`Batch`** (token ends, width, borrowed output) with **`validate`** (growing boundaries over the context, vocabulary, the output's exact size and its non-aliasing against the request's storage), and the overlap rule. Upstream's MRL walk passes plus a batch walk. Gate: lanes 98 / 0, `cargo clippy -p tensorfold-lanes --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-twentieth tranche of the synced census — the Metal HC activation adapter)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `hc_activation_metal_impl.zig` | 67 | `crates/core/src/hc_activation_metal_impl.rs` | The hyper-connection activations bound as checked device views before any command: the control names, the **`View`** (the buffer's device identity, the in-bounds span, the address sum), the **`source`** splice (both wrapper headers exactly once, the contract define when controls), and the **`Kernels`** (the compiled pipelines with their thread bound checked, and the encode validating the layout before binding the buffers, the params and the dispatch). One walk pins the splice (upstream carries none in the file); the device encode rides the Metal session. Gate: core 181 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-twenty-first tranche of the synced census — the Metal HC pointwise adapter)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `hc_pointwise_metal_impl.zig` | 54 | `crates/core/src/hc_pointwise_metal_impl.rs` | The branch/output gates validating every borrowed view before the first binding: the control names, the shared view and source splice (from the activation adapter), the device identity and in-bounds span per view, the layout's four ranges validated together, and the dispatch with the params and the barrier. One walk pins the control names (upstream carries none in the adapter). `weight_only::Range` gained its default for the range table. Gate: core 182 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-twenty-second tranche of the synced census — the Metal weight-only adapter)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `weight_only_metal_impl.zig` | 76 | `crates/core/src/weight_only_metal_impl.rs` | The shared projection launch adapter: the five controls, the checked views (device identity, span, address), the source splice with the contract define, the compiled pipelines (thread and SIMD-width bounds), and the encode binding the five buffers and two param records, with the production grid by rows (8 columns decoding, 16 x 4 prefill) and the controls' own. One walk pins the splice. Gate: core 183 / 0, `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-twenty-third tranche of the synced census — the CUDA weight-only adapter)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `weight_only_cuda_impl.zig` | 61 | `crates/qwen4/src/weight_only_cuda_impl.rs` | The shared projection launch adapter over the port's CUDA crate, instantiated in the family crate that owns the dependency (as upstream instantiates it in the owning module): the five controls, the checked views, the module load with its thread bound, a close that consumes the kernels (the port's module frees with its owner's drop, upstream's unload), and the encode binding the five ranges and the param records with the (ceil(n/4), rows) grid. One walk pins the names. `weight_only::WeightOnlyError` gained the adapter's context/threads/control variants (upstream's own set). Gate: qwen4 87 / 0, `cargo clippy -p tensorfold-qwen4 -p tensorfold-core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-twenty-fourth tranche of the synced census — the CUDA HC pointwise adapter)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `hc_pointwise_cuda_impl.zig` | 55 | `crates/qwen4/src/hc_pointwise_cuda_impl.rs` | The CUDA branch/output gates over the port's CUDA crate: the four controls, the checked views, the module load with its 256-thread bound, the consuming close, and the encode passing the four addresses and the eight policy words to the (ceil(n/256)) grid. One walk pins the names. `hc_pointwise::HcPointwiseError` gained the adapter's context/threads/control variants. Gate: qwen4 88 / 0, core 184 / 0, both clippy `-D warnings` clean.

## Ported (Phase 3, three-hundred-twenty-fifth tranche of the synced census — the CUDA HC activation adapter)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `hc_activation_cuda_impl.zig` | 57 | `crates/qwen4/src/hc_activation_cuda_impl.rs` | The CUDA hyper-connection activation over the port's CUDA crate: the four controls, the checked views, the module load with its 256-thread bound, the consuming close, and the encode passing the two addresses and the four shape words to the ceil(n/256) grid. One walk pins the names. `hc_activation::HcActivationError` gained the adapter's context/threads/control variants. Gate: qwen4 89 / 0, core 185 / 0, both clippy `-D warnings` clean.

## Ported (Phase 3, three-hundred-twenty-sixth tranche of the synced census — the prefix owner)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `owned.zig` | 49 | `crates/core/src/owned.rs` | Successfully acquired resources belong to a prefix immediately: the owner keeps buffers and queues (the port's reference-counted handles, upstream's retained objects), drains every kept queue (a committed, waited command buffer, or the `Waiter` trait's submit), and releases last-first. One walk drives it on the real GPU (kept buffer and queue, both drains, the release leaving the caller's handles valid). Gate: core 186 / 0, `cargo clippy -p core --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-twenty-seventh tranche of the synced census — six Flash Next host leaves)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `flashnext/proposal_table.zig`, `load_prefix.zig`, `fsr_buffer.zig`, `gdn_source.zig`, `tp_job.zig`, `spec.zig` | 2-20 each | `crates/flashnext/src/{proposal_table,load_prefix,fsr_buffer,gdn_source,tp_job,spec}.rs` | The built-in draft table (the shipped text embedded), the loader prefix that frees a failed construction's run, the buffer whose ownership transfers only after registration, the checked GDN source edits (last-row and peer variants, exactly-once anchors), the host queue records (write and job), and the affine spec declaration (bits/group admitted, the packed words counted). The family root (`flashnext.zig`, the module index) rides `lib.rs`. Seven walks cover the new modules. Gate: flashnext 76 / 0, `cargo clippy -p tensorfold-flashnext --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-twenty-eighth tranche of the synced census — five more Flash Next leaves)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cuda_gradient_gate.zig`, `tp_poll.zig`, `shape_edit.zig`, `cuda_norms.zig`, `vision_memory.zig` | 20-35 each | `crates/flashnext/src/{cuda_gradient_gate,tp_poll,shape_edit,cuda_norms,vision_memory}.rs` | The 0.15 gradient gate over both paths/steps/samples (upstream's walk); the bounded spin before a sleep with both bounds (a walk); the checked shape edits (upstream's rules in an engine-importable file); the checkpoint-wide norm convention's offset by median and share (upstream's walk, mixed and non-finite refused); and the vision path's byte plan folded into the startup extra. Gate: flashnext 85 / 0, `cargo clippy -p tensorfold-flashnext --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-twenty-ninth tranche of the synced census — the scale pair table and host sync stats)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `scale_pairs.zig`, `tp_sync_stats.zig` | 45 + 56 | `crates/flashnext/src/{scale_pairs,tp_sync_stats}.rs` | The bf16 (scale, bias) pairs indexed by first-seen order through an open-addressed table (upstream's walk recovering each group's values); and the optional host-wall timing of handoffs (a stage span on a `Clock` trait, the per-kind buckets, the periodic mean/max report). Gate: flashnext 87 / 0, `cargo clippy -p tensorfold-flashnext --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-thirtieth tranche of the synced census — the rotary config and the pack source binding)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `rotary_config.zig`, `pack_source_binding.zig` | 40 + 53 | `crates/flashnext/src/{rotary_config,pack_source_binding}.rs` | The engine's 35-word static rotary table (the log2 base, the flag, the scale, the YaRN frequencies from the core's shared computation); and the source metadata binding (the stable lines in order and each payload after its saved one; the payload-only evidence by shard). The walk for the table pins its words; the binding's walk pins the ordering rules it found (a short current list with an intervening stable line does not match, as upstream's walk implies). Gate: flashnext 89 / 0, `cargo clippy -p tensorfold-flashnext --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-thirty-first tranche of the synced census — the rotary domain and the batched MTP plan)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `rotary_domain.zig`, `cuda_mtp_plan.zig` | 35 + 61 | `crates/flashnext/src/{rotary_domain,cuda_mtp_plan}.rs` | The six contract rotary roles' finite scalar domain (the stride, the count, the point with the M-RoPE axis rule, the mode tables and their byte-exact identification) and the batched MTP head's plan (the piece rows, the lean prefill piece, the reserve arithmetic, the capacity-bounded plan and the lanes' grouping with the first lane always in). One walk each pins them (upstream carries none in either file). Gate: flashnext 91 / 0, `cargo clippy -p tensorfold-flashnext --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-thirty-second tranche of the synced census — the rotary fixture and the HC source specialization)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `rotary_fixture.zig`, `hybrid_hc_sources.zig` | 33 + 45 | `crates/flashnext/src/{rotary_fixture,hybrid_hc_sources}.rs` | The exact finite normalization fixtures keyed by their original bytes (the bf16 conversion, the per-role kind count, the deterministic width/weight/input construction, and the reverse match over kinds and phases; a walk proves each fixture matches itself and a changed byte does not) and the HC norm/mix/act source specialization (the geometry gates, the reserved declarations read from the maintained bodies, the stream and hidden widths spliced, the renamed kernels, and the silu rewrite; a walk over anchor-complete synthetic sources, with moved boundaries failing closed). Gate: flashnext 93 / 0, `cargo clippy -p tensorfold-flashnext --all-targets -- -D warnings` clean.

## Ported (Phase 3, three-hundred-thirty-third tranche of the synced census — the PLE CUDA source specialization)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `hybrid_ple_source.zig` | 22 | `crates/flashnext/src/hybrid_ple_source.rs` | The dense PLE CUDA kernels rewritten for packed inputs and F32 convolution weights: the gate's renamed kernel with packed key/value addressing and the rounded dot, the conv's float weights, the exact sigmoid and silu forms, and the serial block sum glued in. The maintained text is the caller's (upstream embeds it). One walk over an anchor-complete synthetic source (a missing or repeated anchor fails closed).

## Ported (Phase 3, three-hundred-thirty-fourth tranche of the synced census — the FSR expert source edits)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fsr_source.zig` | 46 | `crates/flashnext/src/fsr_source.rs` | Slot addressing for the recorded expert arithmetic: the checked once-edits that bind the slot map and stride table into the gate or down kernel (the parameter declaration, the call's address arithmetic), the thread-group reservation through the geometry rules, and the refusals for a moved anchor or a conflicting reservation. One walk over both kinds plus the refusals (a reservation exists only before the marker, as the rule reads the prefix).

## Ported (Phase 3, three-hundred-thirty-fifth tranche of the synced census — the replay HC source)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `replay_hc_source.zig` | 75 | `crates/flashnext/src/replay_hc_source.rs` | The unchanged embedded shader source replay compilation uses: the HC up-projection kernel (3,564 bytes) kept verbatim as a raw string, its anchors and end pinned by a walk.

## Ported (Phase 3, three-hundred-thirty-sixth tranche of the synced census — the FSR x-new source edits)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fsr_xnew_source.zig` | 36 | `crates/flashnext/src/fsr_xnew_source.rs` | Slotted addresses in the resident six-bit row kernels, all sums and rounding unchanged: the checked edits binding the slot map/strides into both x kernels' parameters and address expressions, the removed expert prefixes, and the thread-group reservations of the x-gate/x-down/route kernels. A walk over an anchor-complete synthetic source, an already-patched or moved source refusing.

## Ported (Phase 3, three-hundred-thirty-seventh tranche of the synced census — the FSR prompt source edits)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fsr_prompt_source.zig` | 53 | `crates/flashnext/src/fsr_prompt_source.rs` | Address-only variants of the expert prompt kernels, the tensor arithmetic unchanged: the checked signature and call-site rewrites, the row expression split into a slot-addressed gather plus the widened table adds (the wide variant's own set), and each named gather kernel's parameter binding with its reservation. A walk over an anchor-complete narrow source (an already-patched or moved one refusing).

## Ported (Phase 3, three-hundred-thirty-eighth tranche of the synced census — the GDN hybrid sources)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `hybrid_sources.zig` | 82 | `crates/flashnext/src/hybrid_sources.rs` | The checked GDN specializations, every edit anchored exactly once: the Metal chain (the head-count gate, the recorded math sliced and rewritten to the absolute-value sigmoid/silu forms, the runtime head geometry, the widened weight reads, the round controls, and the strided state stores) and the CUDA chain (runtime head counts, the renamed kernel, the local sigmoid/silu, the void weight pointers with their flag-decoded reads, the round flags, and the kept verified rows). A walk pins the shape gate and the fail-closed boundaries.

## Ported (Phase 3, three-hundred-thirty-ninth tranche of the synced census — the rows-over record)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `rows_over.zig` | 68 | `crates/core/src/rows_over.rs` | Why a save found no room under --learn-gib: the weighed sums (others, held, new, cap), the sweep's failures (the first refused identity kept, the unsized root case with its named identity), the empty case, and the one-line record with its OverCap wrapper. The Zig module's `anyerror` values become the port's error names; the `unsized` field is `unsized_` (a Rust keyword). One walk pins the sums, the first-failure rule and both printed forms.

## Ported (Phase 3, three-hundred-fortieth tranche of the synced census — MXFP4)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `mxfp4.zig` | 69 | `crates/core/src/mxfp4.rs` | Host-only MXFP4: the UE8M0 scale (2^(code-127), 255 refused), the E2M1 code table, the explicit nibble order, one 16-byte block decoded as fp64 (signed zero preserved), and the stored host view over two u8 tensors (shapes, extents and the row/index bounds checked) with per-value and per-row decode. Two walks pin the scale/code/order arithmetic and the host gates (upstream carries none in the file).

## Ported (Phase 3, three-hundred-forty-first tranche of the synced census — the platform shims' host pieces)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `platform/grammar_library.zig`, `platform/experimental.zig` | 3 + 10 | `crates/core/src/platform.rs` | The grammar runtime's pinned source and clone instruction; and the experimental release gate (the DeepSeek message, the opt-in refusal reading TF_EXPERIMENTAL's value). A walk pins the gate. `platform/isolate.zig` (the forked test child) is served by Rust's own per-test harness, and the FFI memory shims consolidate with the engine's platform tranche.

## Reconciled (Phase 3, three-hundred-forty-second tranche of the synced census — the learned change's shape)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `living/learn_shape.zig` (through `families/nemotron/adapters.zig`) | 25 | `crates/nemotron/src/adapters.rs` (updated) | The learned change's shape: the port's `MAX_RANK` follows the upstream's growth from 512 to 2048 (a hundred and twenty-eight lessons' blocks), and the new `SETTLE` (60) and `HYPER_AT` (the rate halving three times at most) join the constants. The nemotron suite stays green (58 unit + 2 integration), with a walk for the step schedule. This is the issue's family-reconciliation track: the new upstream value ported into the already-ported family.

## Ported (Phase 3, three-hundred-forty-third tranche of the synced census — the pocket round's clock)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `living/pocket_clock.zig` | 37 | `crates/nemotron/src/pocket_clock.rs` | Where a pocket lesson's round spends its time: the five phases, the trainer pass/row counts, and the round clock that accumulates each phase (seconds, passes, rows), prints its one line and clears for the next round, plus the awake clock as the port's `Clock` trait. One walk pins the accumulation, the print and the reset (upstream carries none in the file).

## Ported (Phase 3, three-hundred-forty-fourth tranche of the synced census — the queued flight's fallback)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/flight_fallback.zig` | 44 | `crates/qwen27/src/flight_fallback.rs` | A queued one-row flight that cannot stage its uploads takes the synchronous step instead of failing the reply: the staging predicate, the `Flight` trait for the runner's two steps, and the fallback that runs sync only on a staging error. All three upstream walks pass (the overflow falls back, a queued handle skips sync, every other error still fails).

## Ported (Phase 3, three-hundred-forty-fifth tranche of the synced census — the MTP widths and the prompt cuts)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/mtp_widths.zig`, `families/nemotron/cuda_prompt_cuts.zig` | 44 + 45 | `crates/qwen27/src/mtp_widths.rs`, `crates/nemotron/src/cuda_prompt_cuts.rs` | The MTP head's router/gate widths as their tensors declare them (the u32 words and scale groups to bits and group, the admitted sets, the shared-gate and routed-width gates) with upstream's walk; and where a prompt pass cuts its chunks (a step, the prompt's end, the first cut before them) with upstream's two walks proving a row's bits are the same wherever the cuts fall.

## Ported (Phase 3, three-hundred-forty-sixth tranche of the synced census — the startup line and the MTP chance)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `native/qwen27_startup.zig`, `families/glm/cuda_mtp_chance.zig` | 44 + 46 | `crates/qwen27/src/startup_line.rs`, `crates/glm/src/cuda_mtp_chance.rs` | The 27B server's startup line (the drafting clause by streams and draft slots for a named drafter, the stream/context line with its images suffix) with upstream's walk plus a clause walk; and the MTP draft's chance (the ranks' top-1 with the lowest id on a tie, its whole-vocabulary softmax when the sums ride) with upstream's exact walk.

## Ported (Phase 3, three-hundred-forty-seventh tranche of the synced census — the phrase search)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/cortheon/phrase.zig` | 45 | `crates/server/src/phrase.rs` | Phrase search preserving UTF-8 byte offsets: the ASCII fast path (byte-wise case folding) and the accented path folding the seven Spanish capital pairs after their 0xc3 lead, leaving other accents and malformed UTF-8 distinct. Both upstream walks pass (all seven pairs in either direction at offset 0, the mixed phrase at 2 and not past it, ASCII, other accents and malformed bytes).

## Ported (Phase 3, three-hundred-forty-eighth tranche of the synced census — the public address and the attention projection)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/public_address.zig`, `families/qwen27/attention_input.zig` | 47 + 50 | `crates/server/src/public_address.rs`, `crates/qwen27/src/attention_input.rs` | The address admission (metadata host names blocked before resolution, the fourteen IPv4 ranges and the IPv6 unicast exclusions, the special 168.63.129.16) with upstream's host walk plus an address walk; and the attention projection stage (the q projection from `t0` with the sums offset, the interleaved kv over all rows, the barrier) as one `AttentionStage` object (the port cannot share `&mut` twice as upstream's pointers do) with a `Fields` source, upstream's walk asserting the call order for three row counts.

## Ported (Phase 3, three-hundred-forty-ninth tranche of the synced census — XXH64 and the prompt marks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/xxhash64.zig`, `families/qwen27/prompt_marks.zig` | 106 + 92 | `crates/core/src/xxhash64.rs`, `crates/qwen27/src/prompt_marks.rs` | XXH64 (the EXLR8 checksum) as a streaming hasher that agrees with the one-shot at every length, seed and split (the empty input pinned to the spec's value; a second independent implementation cross-checks the one-shot); and the prompt-cache marks (four sorted interior destinations, a fifth becoming the chunk end, the per-layer four-copy layout, and the published position checked against its slot and completed end) with all three upstream walks passing.

## Ported (Phase 3, three-hundred-fiftieth tranche of the synced census — the RoPE config reader)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/rope_config.zig` | 134 | `crates/core/src/rope_config.rs` | A tower's RoPE keys read one way: the `rope_parameters` object (absent or null as None, a non-object refused), the typed key naming any non-default RoPE, the legacy `rope_scaling` presence, the scaled key in either form, the `From`-directed pick (params only, both, or truthy), Python's JSON truth, and the block the parameters come from (a legacy object wins; a non-null non-object is refused). All three upstream walks pass.

## Ported (Phase 3, three-hundred-fifty-first tranche of the synced census — the affine formats' resolution)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/dflash_affine.zig` | 144 | `crates/core/src/dflash_affine.rs` | Resolving checkpoint affine formats and per-module aliases without changing native words or floating metadata: the width `Spec` and its admitted sets, the block search (root then text tower, `quantization` then `quantization_config`), and **`Formats`** (parse, the MLX/affine method gate, and **`resolve`** by canonical module key with booleans inheriting or dropping the global, empty objects dropping, object overrides defaulting to 4 bits, and conflicting aliases refused). All six upstream walks pass (every width/group, dense and mixed overrides, root precedence, conflicting aliases, the malformed metadata, and no-metadata staying explicit).

## Ported (Phase 3, three-hundred-fifty-second tranche of the synced census — the QK reference)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/qk_ref.zig` | 143 | `crates/core/src/qk_ref.rs` | One head's QK norm and rotate-half RoPE in float64, the reference for every backend: the point value (RMS by the weight, the paired halves' rotation), the range form over an inverse's spread and per-operation strays (interval products widened, NaN through), the unit-norm v head, and the squares. Both upstream walks pass (the pair rotation; the rounding points equal the point value with no options and MLX's row order reproduced, most outputs decided under the strays). The port's generator replays the draws, a uniform standing in for the normal since the properties are distribution-free.

## Ported (Phase 3, three-hundred-fifty-third tranche of the synced census — the row/state name chain)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/rows_chain.zig` | 163 | `crates/core/src/rows_chain.rs` | Row blocks' and states' names: the store **`Keying`** (identity, grid, optional full context, block, lookahead, planned) seeded into a SHA-256, the little-endian word walk, the clipped spans and starts, the block chain (each block hashing the previous digest, its tokens, its edges, its lookahead, and a planned next start) and the state name (position, every token read, the spans and starts below). All three upstream walks pass (a block follows its tokens and lookahead but never a later token; spans, the chunk end, the group and the identity each move a name; an unplanned family ignores chunk starts), plus the stem/hex walk.

## Reconciled (Phase 3, three-hundred-fifty-fourth tranche of the synced census — the resumable stop scan)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/reply_stops.zig` (against the ported `reply_text.Stops`) | 142 | `crates/server/src/reply_text.rs` (extended) | The synced upstream split the stop handling into its own file, changed `tail` from characters to **bytes** (a token may carry one byte), and added the **resumable scan**: a scan record (the memoized cut, what was searched, the held tail) that resumes each search where the last chunk left it, holding only the suffix that could still grow into a stop. Both reconciling changes are in the ported `Stops`, and the two upstream walks that do not need the unported split scan pass (every prefix's resuming scan equals a fresh one, the held-back suffix tracked and re-searched). Server 197 / 0.

## Ported (Phase 3, three-hundred-fifty-fifth tranche of the synced census — the seen URL set)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/cortheon/seen.zig` | 162 | `crates/server/src/seen.rs` | Which URLs the fetch tool may read: the compared form of a URL (scheme and host lowercased, the default port, fragment and trailing slash dropped), the bounded set of URLs the conversation showed (extracted from text, capped at 4096), and the registry allowlist (one named package's JSON on PyPI, npm with scoped names, or crates.io, path-exact and query-free, names length- and charset-checked). All three upstream walks pass (the comparison forms; shown-only plus the registry list; the case-insensitive hosts).

## Ported (Phase 3, three-hundred-fifty-sixth tranche of the synced census — the EOS phase)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/eos_phase.zig` | 94 | `crates/server/src/eos_phase.rs` | A reply's end tokens under its grammar: the phase (none, waiting for the token after the think close, on) with its next step, the ends rule (any end token, and with ignore_eos only one under the grammar), the keeps-trailing negation, and a chunk's streamed prefix judged token by token at its own phase. All three upstream walks pass (a chunk's end token judged at its own phase; keeps-trailing exactly when it does not end; no-ignore_eos ending any end token and ignore_eos keeping them all without a grammar).

## Ported (Phase 3, three-hundred-fifty-seventh tranche of the synced census — the tool-envelope closer)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/tool_json_close.zig` | 75 | `crates/server/src/tool_json_close.rs` | The legacy envelope closer outside a JSON-led payload's strings, retained between stream feeds: the first non-blank byte decides JSON-led, a non-JSON payload finds the first closer anywhere (resuming where a partial closer may begin), and a JSON payload tracks its strings and escapes, returning a closer only when whole and outside them (a cut closer waits for the next feed). Upstream's walk passes both whole and fed a byte at a time. It caught a real semantic slip in the port: Zig's `startsWithIgnoreCase(haystack, needle)` admits a needle longer than the remaining text's prefix check, which the fed walk exposed.

## Ported (Phase 3, three-hundred-fifty-eighth tranche of the synced census — the slide span)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/slide_span.zig` | 93 | `crates/server/src/slide_span.rs` | Whole subject phrases for near-miss replacements, separate from a single-word key: the possessive-stripped word, the whitespace rule, **`subject`** (the keyed phrase extended over adjacent known names separated only by whitespace, ending when the adjacency breaks), **`find`** (a phrase's first whole occurrence, neither end inside a longer name, the endings walked by bare length) and **`replace`** (once, possessive preserved). Both upstream walks pass.

## Ported (Phase 3, three-hundred-fifty-ninth tranche of the synced census — the held-out pick)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/slide_pick.zig` | 92 | `crates/server/src/slide_pick.rs` | Which of a fact's questions check its lesson: the Dice share of two questions' words (case-insensitive, possessives as their owners), the stray-word penalty (a notable word neither the fact nor another question says), and the two held-out picks by shared typicality, never the first. Both upstream walks pass (a vague wording never picked for the dog or the sister), plus a Dice/owner walk.

## Ported (Phase 3, three-hundred-sixtieth tranche of the synced census — whom a question asks about)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/slide_whom.zig` | 204 | `crates/server/src/slide_whom.rs` | Whom a question asks about: the yes/no form of the user's own life (never "Do you remember"), the multilingual first-person words, whether a phrase opens with the user as subject, the first-person test (I/my, never your, you once, with the Japanese markers), the model-directed test, the question re-addressed to the model (my→your, I→you, with the verb fixes), the someone-else test against a fact's named people, and the question re-addressed about a known person (my X's, do→does my X). All seven upstream walks pass.

## Ported (Phase 3, three-hundred-sixty-first tranche of the synced census — the untold questions)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/slide_untold.zig` | 65 | `crates/server/src/slide_untold.rs` | Questions about the user no lesson tells: the checked set (asked every round, never trained, a lesson that makes one invent a fact taken out), the kept set (trained to keep their answers), the protected check (case and space insensitive), the taught check against a lesson's own questions, and the unjudged rule (an invented-fact check only when unchanged, any other when alike). All three upstream walks pass.

## Ported (Phase 3, three-hundred-sixty-second tranche of the synced census — the KV ledger)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/kv_ledger.zig` | 182 | `crates/core/src/kv_ledger.rs` | The byte budget admitted requests promise from: the **`Lease`** (its promised bytes and standing-stream binding), the **`Standing`** streams, the pool's **`Pages`** as a sub-count over the **`CountedPool`** trait (upstream's ctx + fn pointers), and the **`Ledger`** — whole-budget-from-pages, free (standing streams, leases and used pool pages subtracted), price (a free standing stream pays the first part), fits (reclaimable pages as room) and holds (none), want and its gate entry, detach, promise/grow/finish with the standing-stream binding, and idle. All five upstream walks pass (the budget edges, finish once, the zero total, the standing stream, full pricing without one), plus a paged-pool walk over a fake.

## Ported (Phase 3, three-hundred-sixty-third tranche of the synced census — the tree slot planner)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tree_slots.zig` | 206 | `crates/core/src/tree_slots.rs` | Depth-first trees that recycle a parent's register slot at its last child while preserving original output rows: the **`Step`** record, **`build`** (subtree sizes, then the heavy-last depth-first walk, the peak slots), **`flows`** (a schedule as packed row/restore/save words, false for a forest) and **`validate`** (each row once, its parent the read slot's owner, the root reading none). All six upstream walks pass (the retained parent state with the largest child last, the flow words replaying the same values, chains one slot and stars two, the balanced tree's seven, forests, and the irregular replay).

## Ported (Phase 3, three-hundred-sixty-fourth tranche of the synced census — the startup receipt)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/startup_receipt.zig` | 177 | `crates/core/src/startup_receipt.rs` | Optional startup spans on the serving clock, nested phases inclusive: the nineteen phases, the per-phase range (first start, last end, accumulating totals and calls), the receipt record, the state (start/end/finish, ready once the target is named and the model ready, the first completion once after ready), and the process-wide hooks behind a mutex with the clock a trait (enable/disable, offset, spans, target, ready, complete). All three upstream walks pass (never ready early and completion once; repeated builds counting work; disabled hooks needing no clock).

## Ported (Phase 3, three-hundred-sixty-fifth tranche of the synced census — the Python-flavoured JSON accessors)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/json.zig` | 180 | `crates/server/src/json.rs` | JSON as Python's json module holds it, over the port's `serde_json::Value` (the parse and write halves already ported): the field accessors (get, present-and-not-null, has), the string/array reads, Python truthiness, strField, typeIs, the first truthy key, the bool-as-number and int reads, truthyField, strOr, intValue, the shallow and deep copies, Python's `==` (1 == 1.0, True == 1, order-free objects), and stringify/quote over the ported writer. Two walks cover the accessors and the equality.

## Ported (Phase 3, three-hundred-sixty-sixth tranche of the synced census — the pass metrics)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `metal/pass_metrics.zig` | 177 | `crates/metal/src/pass_metrics.rs` | Opt-in thread-local pass receipts partitioning host time across six phases without splitting GPU command buffers: the bucket records (host, wait, GPU times and the counts), the begin/end pass with its clock, the phase scopes that charge and restore, the wait/commit/buffer/allocation counters, and the counting allocator helper (the port's stand-in for Zig's allocator vtable). All four upstream walks pass (nested scopes, the disabled pass, a deferred keep closing the previous pass, a disabled scope not charging a later one).

## Ported (Phase 3, three-hundred-sixty-seventh tranche of the synced census — the phase trace)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `metal/phase_trace.zig` | 255 | `crates/metal/src/phase_trace.rs` | Bounded timestamp receipts from existing command-buffer waits: the command kinds and records, the round's request metadata and receipt, the trace over a thread-local current round (the port's bracketed erased pointer), the submission and wait bookkeeping matched by key and use, the next-request comparison, the log line, and **finish** (the target and argmax spans, the validity rules, the argmax boundary, and the union of covered work between the target's end and the argmax's start). The command buffer's reads are the `TracedCommand` trait. All four upstream walks pass (off reading nothing; both verify queues; the covered union excluding argmax; missing feedback, overflow and transitions). Gate: metal 20 / 0, clippy clean on the new file.

## Ported (Phase 3, three-hundred-sixty-eighth tranche of the synced census — the speech silence guard)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/speech_guard.zig` | 276 | `crates/core/src/speech_guard.rs` | Frame-level silence accounting for speech backends: the threshold **`Config`** with its validation (finite ordered seconds, an explicit floor, the mid pair, the onset pair), the enabled/refusal/startup-sentence rules, and the running **`Guard`** (the floor power, the limits in samples, per-frame accounting that resets on voiced frames, the tail and onset trips, and the end-of-speech mid trip needing both its silent run and prior voiced audio). All eleven upstream walks pass (the frame boundary latching, quiet voiced frames, the threshold validation table, the mid trips, the tail-not-mid, the flag refusals, the startup sentences, the voiced calibration, and the onset+mid together).

## Ported (Phase 3, three-hundred-sixty-ninth tranche of the synced census — the row cutover)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/row_cutover.zig` | 118 | `crates/core/src/row_cutover.rs` | The row projection's narrow/wide cutover by chip: the six code widths, the tier read from the Metal device name (Apple M<n> base, Pro/Max/Ultra the tier; anything else no tier), the cutover table (generation 17 at 8 rows for every width, the M5 Max narrow except 2 bits at 32), the lookup by generation then exact tier, the per-width routing test, and the key line the measurement tool prints. All five upstream walks pass (the generation coverage, the M5 Max's measurements, the name parsing with its unknown forms, the key lines, and the per-width routing).

## Ported (Phase 3, three-hundred-seventieth tranche of the synced census — the audio resampler)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/audio.zig` | 111 | `crates/core/src/audio.rs` | torchaudio's `sinc_interp_hann` resample in fp32: the rational rate, the per-phase sinc-Hann kernel table, and the padded gather into the torchaudio output length. All three upstream walks pass (a constant's level and output length, a sine's frequency and amplitude both down and up, and an impulse's localized symmetric kernel with its DC gain).

## Ported (Phase 3, three-hundred-seventy-first tranche of the synced census — Qwen-VL M-RoPE)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/qwen_vl/rope.zig` | 123 | `crates/core/src/qwen_vl_rope.rs` | Qwen-VL's M-RoPE positions: the image spans (grid merged, base and shift), the layout over a prompt with its placeholder runs checked, each row's (t, h, w) (an image row's grid place, any other row shifted), the held-row query, and the interleaved-section axis. All four upstream walks pass (the one-image layout's rows, two images' shifts and the identity, the bad placeholders, and the 27B's [11, 11, 10] sections).

## Ported (Phase 3, three-hundred-seventy-second tranche of the synced census — the picture orientation)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/picture/tags.zig` | 124 | `crates/core/src/picture_tags.rs` | A picture's orientation as Pillow read it: EXIF IFD0's 0x0112 first (either byte order, the value read by its TIFF type through the Entry's numeric conversion, only 2-8 surviving), else XMP's first quoted or element-style digit; an unreadable EXIF block refused or ignored per the caller. Upstream's walk passes (both byte orders, the XMP fallbacks, the invalid block, and the byte-typed tag that suppresses XMP and turns nothing).

## Ported (Phase 3, three-hundred-seventy-third tranche of the synced census — the lane trace)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/lanes/lane_trace.zig` | 120 | `crates/lanes/src/lane_trace.rs` | The optional per-action JSON-lines trace: the five action kinds, the event with its prompt-row span and failure mark, the clock and file behind the `TF_LANE_TRACE` environment variable, the open-into/drop helpers, and one streaming write a line that stops the trace (once, with a warning) on a short write rather than emitting a partial line. Upstream's line-format walk passes, plus an end/failed walk.

## Ported (Phase 3, three-hundred-seventy-fourth tranche of the synced census — the FSR reader)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/reader.zig` | 124 | `crates/core/src/fsr_reader.rs` | Exact bounded positional reads over the `FsrReader` trait (size and positional reads; the optional batched read and rolling widths are a later performance shape, recorded): the span validation, the retrying whole read that refuses a changed file, the expert's all-or-none components, and the bounded batch (every file validated first, contiguous runs coalesced, the final length re-check before publication). Three walks cover the span reads, an expert, and the batch's run merge with its refusals.

## Ported (Phase 3, three-hundred-seventy-fifth tranche of the synced census — the added-token trie)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tokenizer/trie.zig` | 70 | `crates/core/src/tokenizer/trie.rs` | The byte trie over added-token contents for leftmost-longest matching: a per-first-byte root table, the edge map, the token ends, the insert, the longest match at a position, and the counted walk (with the one-first-byte fast path and the matcher work). Two walks cover the leftmost-longest behavior across several first bytes and the fast path against the full scan.

## Ported (Phase 3, three-hundred-seventy-sixth tranche of the synced census — the bounded config reader)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `checkpoint_config.zig` | 81 | `crates/core/src/checkpoint_config.rs` | One bounded checkpoint-config reader: `config.json` from a directory, absent as None but a failed read as its refusal with a diagnostic (the size and the 64 MiB bound named), a non-file refused by name, and the over-limit case at exactly the bound admitted; the qwen4_moe to qwen4_exp model-type canonicalization; and the optional wrapper. Both upstream walks pass (the name mapping with every other type unchanged; the 64 MiB bound inclusive, the missing file, and the directory refused).

## Ported (Phase 3, three-hundred-seventy-seventh tranche of the synced census — the readout request)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `lanes/readout.zig` | 71 | `crates/lanes/src/readout.rs` | Readout requests: the kind and the known question types, the engine's **`Info`** bounds, the **`Spec`** (question and option spans, types, option-to-question ids, the borrowed BF16 logits) with **`validate`** (served kind, prompt bounds, sized question/option lists, spans inside, known types, contiguous option groups, and the logits never aliasing an input), and the **`admit`** over the `Engine`/`Request` traits (nothing generated, drafted, sampled, constrained or shown). Every refusal is one `ReadoutError` variant a caller can branch on (rust-errors: the internal closed set stays an enum). Two walks cover the validation rules and the admission.

## Ported (Phase 3, three-hundred-seventy-eighth tranche of the synced census — the hold price)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `lanes/hold_price.zig` | 84 | `crates/lanes/src/hold_price.rs` | A drafter's hold pass priced from its timed passes: linear in depth at each timed stream count (interpolating the neighboring depths or extrapolating the nearest end segment), then linear in streams (past the widest by its slope, or a pure ratio with nothing below). Both upstream walks pass exactly (the measured transitions and the adjacent segment; between and past the timed passes).

## Ported (Phase 3, three-hundred-seventy-ninth tranche of the synced census — the long loop index)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `lanes/long_loop.zig` | 115 | `crates/lanes/src/long_loop.rs` | Long reasoning loops: a repeated passage found from where each 32-token run ended. The index chains each run's end to the previous end with the same hash (reserved before publication, committed without a failing allocation), and `cycle_at` walks back to a run at least the shortest period old, then checks max(period, 1024) tokens all equal to a period before. Both upstream walks pass (a repeated passage firing at the same token in windows of 1 and 6; no fire for non-repeating or nearly-repeated text). The crate now names its core dependency for the shared Wyhash and test generator.

## Ported (Phase 3, three-hundred-eightieth tranche of the synced census — the pocket usage)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `lanes/pocket_usage.zig` | 141 | `crates/lanes/src/pocket_usage.rs` | Prompt firing receipts: the audit floor and layer ceiling, the enable rule (learning and forgetting, and only the legacy branch with a consuming observer), the 64-neuron mask with its completeness mark (merge, has), the firing rule, the Metal products (widths past 64 or a non-finite activation marking incomplete without shifting), the observer trait, and the row-mask **`Capture`** (init, chunk start over the prefix's union, per-layer row writes, the union through a position, and a saved restore). Both upstream walks pass (the strict floor, negative firing, the interior marks and restored prefixes; 64/65/128 neurons never shifting outside the mask).

## Ported (Phase 3, three-hundred-eighty-first tranche of the synced census — the depth constants)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `lanes/depth_constants.zig` | 20 | `crates/lanes/src/depth_constants.rs` | The depth policy's tunables as a model supplies them: the fixed draft block, the shared step, the acceptance and cost rates, the two margins, the probe cadence and wait bound, the three slacks, the copy/floor flags, the drafter's own hold costs and absorb pass, with the source's defaults (one walk pinning them).

## Ported (Phase 3, three-hundred-eighty-second tranche of the synced census — the context window)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `native/cuda_window.zig` | 67 | `crates/cli/src/cuda_window.rs` | A family's context window: the model's own read from config.json (the text tower's first, a positive integer only), the family's raised ceiling through a `FamilyWindow` trait (none by default), the refusals naming the switch, the startup line for a window past the trained one, and the request window (the flag, zero as the model's, the family default within it, never past it). Upstream's two walks pass, plus the config read and the ceiling read. The cli's `ServeFlags` regained `--device`/`--segments`, which the synced serve_cuda reads, and the module list's cfg attributes are whole again.

## Ported (Phase 3, three-hundred-eighty-third tranche of the synced census — the stage frame header)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/frame.zig` | 59 | `crates/fabric/src/stage_frame.rs` | A stage link's 32-byte little-endian frame header ("TFST", version 1, the kind hello/plan/rows/stop, the round, the rows, the payload bytes) with its encode and its decode refusing a wrong magic, version, kind or a payload past the cap. Upstream's walk passes.

## Ported (Phase 3, three-hundred-eighty-fourth tranche of the synced census — the stage payload prefix)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/payload.zig` | 92 | `crates/fabric/src/stage_payload.rs` | The stage protocol's 8-byte payload prefix ("TFSP", version 1, the message describe/ready/plan, the reserved zero) with put/message/expect refusing a wrong magic, version, message or reserved byte; the backend and element-type tags (with a packed type having no whole byte), and the little-endian 32/64-bit accessors. Upstream's walk passes.

## Ported (Phase 3, three-hundred-eighty-fifth tranche of the synced census — the step header)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/step/header.zig` | 141 | `crates/fabric/src/step_header.rs` | The 64-byte little-endian leader step header ("TFSH", version 1, the kind round/state/idle/stop/family, the mode window/prompt, the round, group, section bits, row-map streams and rows, payload bytes, and the family kind and flags) with its encode and its decode refusing a wrong magic, version, kind, mode (a non-round must be a window) or a nonzero reserved tail; the expected-round/group context. All three upstream walks pass (the field round-trip at its design offsets, the named refusals with every reserved byte, the round-before-group refusal).

## Ported (Phase 3, three-hundred-eighty-sixth tranche of the synced census — the step sections)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/step/section.zig` | 308 | `crates/fabric/src/step_section.rs` | A step header's optional sections: the ids (their bits), the 8-byte prefix, the fixed and variable entry sizes, the stream/sampling/patch/copy/snapshot/row records with their writers and readers (the sampling's -0.0 sign and NaN payload kept bit for bit), the padding rule, and the checked **`Section`** in place with its entry accessors and its patch walk. Both upstream walks pass (every entry round-trips; the padding rounds up and refuses past u64).

## Ported (Phase 3, three-hundred-eighty-seventh tranche of the synced census — the stage link's TCP)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/net.zig` | 201 | `crates/fabric/src/stage_net.rs` | TCP for the stage link over libc: the monotonic clock and sleep, the socket tuning (no Nagle, keepalive, no SIGPIPE by platform), the non-blocking and close-on-exec flags, IPv4 resolution, a listener bound to one address only (never the wildcard), the port read, accepts and connects under a deadline with a 50 ms retry, the poll wait, whole sends and exact receives, the hang-up and close. Both upstream walks run on real loopback sockets: bytes traded, a timeout, the hang-up seen as Closed; an unknown host and the wildcard refused, a listener-less connect timed out.

## Ported (Phase 3, three-hundred-eighty-eighth tranche of the synced census — the lesson input)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/slide_input.zig` | 40 | `crates/server/src/slide_input.rs` | Lessons take text only: any media-bearing field (images, image parts, messages, content) refuses before a model or learner call, an array text refuses, a missing or non-string text is its own refusal, and each refusal carries its message. Upstream's walk passes.

## Ported (Phase 3, three-hundred-eighty-ninth tranche of the synced census — the rank key)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `platform/rank_key.zig` | 177 | `crates/core/src/rank_key.rs` | A rank group's shared key: the owner-only regular file (mode checked) read up to 4 KiB, its trailing whitespace dropped and SHA-256'd at a caller's least length; 32 bytes of kernel randomness a nonce; the HMAC-SHA256 over parts (written over the ported SHA-256, the Zig std supplying one); and the constant-time comparison. Two walks cover the digest and length rules, the file mode and type refusals, the MAC binding every part, and the fresh nonces.

## Ported (Phase 3, three-hundred-ninetieth tranche of the synced census — the rank authentication's key half)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `platform/rank_auth.zig` (the key half) | 210 | `crates/core/src/rank_auth.rs` | The constants (the key-file setting, the 32-byte least, the 10 s budget and 2 s hello, the make-key instruction, the 1024-rank ceiling), the five link purposes, the refusal set, the public unkeyed placeholder (the documented digest), the **`Secret`** family (none, from bytes/file/env at the rank length), and **`explain`** (each failure's message naming the setting). One walk pins the placeholder digest, the secret reads and the explanations. The hello/challenge handshake over a socket is the next unit.

## Ported (Phase 3, three-hundred-ninety-first tranche of the synced census — the rank authentication handshake)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `platform/rank_auth.zig` (the handshake half) | 198 | `crates/core/src/rank_auth.rs` (extended) | The hello/challenge proof over a socket: the role-, purpose-, rank- and world-bound proofs and the session key, the 60-byte hello and 76-byte challenge, the connector's half and the acceptor's half (each with the local-peer rule, the keyed mismatch refusals, and the budget/short-hello deadlines), the monotonic clock, the deadline waits with whole sends and receives, and the address helpers (family per platform, loopback and IPv4-mapped, the same-address rule, the log text, the same-host check). Both upstream walks run over real socketpairs and pass (the key required across hosts in both directions, then the same key meeting; the address table with its text forms and the same-host pair).

## Ported (Phase 3, three-hundred-ninety-second tranche of the synced census — the stage ring's secret)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/secret.zig` | 145 | `crates/fabric/src/stage_secret.rs` | The ring's shared secret over the ported core rank key: the 16-byte stage floor, the key from a file or bytes, the nonce and constant-time compare, the role-tagged proof over the label, rank/world, fingerprint and both nonces. All four upstream walks pass (the proof's binding, its exact bytes against the hand-written HMAC, the owner-only file with its length bounds, the 16-byte stage key through a symlink where a rank key needs 32).

## Ported (Phase 3, three-hundred-ninety-third tranche of the synced census — the stage ring)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/ring.zig` | 165 | `crates/fabric/src/stage_ring.rs` | A ring of pipeline stages over TCP: the options (peers in rank order, fingerprint, key, timeouts, payload cap), the listener on this rank's own address, the join (connect next, accept prev, the hello checked for world, neighbour and fingerprint, then the mutual key proof), round-ordered sends and receives with the out-of-order and stop rules, the broken-link latch, and the clean stop. A two-rank ring over loopback trades a plan round and stops cleanly (the walk caught a real ordering bug: the listener must stay open through the accept, as upstream's defer closes it on return).

## Ported (Phase 3, three-hundred-ninety-fourth tranche of the synced census — the stage inbox)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/inbox.zig` | 101 | `crates/fabric/src/stage_inbox.rs` | Rank 0's receive side with rounds in flight: the job record (echo, rows, header, error, done) as an `Arc<(Mutex, Condvar)>` handle, the bounded queue (64) taken in round order by one thread, the first-failure latch that fails every later job, and start/wait/pending/stop. The ring stays a raw pointer the thread reads while its owner holds it (the erased-pointer pattern, documented). Two walks over real two-rank rings: a posted round taken off the ring with its echo and rows, and a stopped peer latching Stopped into later jobs. (The first walk hung in a draft because it popped the queue by hand; the worker's invariant panic caught the test's error, and the fixed walk keeps the caller's own handle.)

## Ported (Phase 3, three-hundred-ninety-fifth tranche of the synced census — the round plan payload)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/plan.zig` (the payload half) | 183 | `crates/fabric/src/stage_plan.rs` | Rank 0's round plan: the stream record (id, op, row window, accepted count, resume position, generation) with its generation check, the limits, the unchecked writer (streams, cuts, the row total, the mode) and the checked encoder, and the decoded **`Plan`** view (each stream and cut read in place, the keep-alive) with every rule: length and reserved bytes first, the mode, the stream ceiling, ordered ids, per-op constraints (open zero, close/cancel no rows, resume within first), the context and row totals, the total agreement and the strictly increasing cuts. Two walks cover the round trip and every refusal.

## Ported (Phase 3, three-hundred-ninety-sixth tranche of the synced census — the boot messages and the rows layout)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/boot.zig` | 270 | `crates/fabric/src/stage_boot.rs` | A stage's boot messages and rank 0's checks: the layer range, the boundary, the shapes, the capped version text and ascending taps, the description (its size, encode, and decode refusing every malformation by name: length, reserved, enums, the packed row dtype, taps in range, the boundary and shapes), the model expectation checked field by field (rank, version, backend, dtype, range, widths, shapes, the owned taps, capacity), the contiguous layout check, the tightest capacity, and the ready report's round trip with only its two flags. Four walks (upstream has none in the file) cover the round trip, the refusals, the expectation order, the layout and the ready flags. |
| `fabric/stage/plan.zig` (the rows half) | 50 | `crates/fabric/src/stage_plan.rs` (extended) | The rows payload's plane-major layout over the boot boundary: the checked products, the row/plane/tap offsets, and the received header checked against the round's plan (the kind, the row count, the exact bytes). A walk pins the layout, the packed-dtype refusal, the overflow and the header checks.

## Ported (Phase 3, three-hundred-ninety-seventh tranche of the synced census — the stage config)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/config.zig` | 128 | `crates/fabric/src/stage_config.rs` | A stage rank's ring settings from the five TF_STAGE_ variables: the 64-rank ceiling, the world and rank bounds, the timeout (a positive second count, a minute by default), the comma-separated host:port peers (every port nonzero, every host named, exactly one a rank), and the owner-only secret file read at the stage floor. The `Lookup` trait stands for the environment. Both upstream walks pass (a three-rank ring with its timeout and key, then the default; every missing or malformed setting refused by name).

## Ported (Phase 3, three-hundred-ninety-eighth tranche of the synced census — the stage keep-alive)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/keepalive.zig` | 101 | `crates/fabric/src/stage_keepalive.rs` | The ring's keep-alive as pure state: rank 0's beat (due after a whole 2 s interval, reset by any plan, an earlier clock never moving it back) and a stage's watch (a frame of any kind revives it, the missed count of strictly-before beats, dead at the third). All three upstream walks pass (the beat's edges, the watch's death boundary and revival, and a beat+watch pair keeping a ring alive for a minute before a silent rank 0 ends it within the expected window).

## Ported (Phase 3, three-hundred-ninety-ninth tranche of the synced census — the stage driver's boot)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/driver.zig` (the boot part) | 132 | `crates/fabric/src/stage_driver.rs` | The driver's boot over the ring: the refusal set, the window and round-entry records, the hop as a trait, the checkpoint fingerprint (SHA-256 of config, version and every rank's range), the echo check, and the two boot rounds (each stage's description then ready report appended round the ring, rank 0 checking every one against its layout, ranges and backend, and returning round 3). Two walks: the fingerprint's binding, and a real two-rank boot handshake over loopback.

## Ported (Phase 3, four-hundredth tranche of the synced census — the stage fixtures)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/fixtures.zig` | 311 | `crates/fabric/src/stage_fixtures.rs` | The golden bytes of every stage protocol message, good and bad: the toy model and rank 0's per-rank expectations, the round's streams and cut, the boxed builder closures (descriptions with edits, plans with edits, poked and shortened bytes, ready reports, rows frames), the fixture table (50+ messages with their wanted refusal names), and the **judge** (a description decoded then checked against its rank's expectation, a ready report, a plan, a rows frame against the round's plan). The walk runs every fixture through the judge and compares the wanted name. The port's `Text`/`Taps` fields are public again (as upstream's are). Fabric 93/0.

## Ported (Phase 3, four-hundred-first tranche of the synced census — the driver's slots)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/driver.zig` (the slots) | 95 | `crates/fabric/src/stage_driver.rs` (extended) | The stream-state core of the driver over the **`Binding`** trait (the engine and its per-stream cache, the shapes, and the device calls: open/close/reset/window/rollback/position): the **`Slot`** record and **`Slots`** (caches opened with cleanup on failure, the live-stream find, the settle that rolls a kept window back and advances the generation, and the apply that opens (checking the reset generation), continues (settling then checking the position), closes or cancels (checking the generation), and refuses a resume in v1). A fake binding walk covers every branch (the open, the duplicate, the position mismatch, the keep, the over-accepted, the unknown, the stale generation, the close and the resume refusal).

## Ported (Phase 3, four-hundred-second tranche of the synced census — the driver's lead)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/driver.zig` (the round and lead, no flights) | 130 | `crates/fabric/src/stage_driver.rs` (extended) | Rank 0's rounds over the binding trait: the **`PartRef`** and the round's parts, the **`Lead`** (the slots, the optional ring as a documented pointer, the limits, the round counter and the two half-plan buffers) with its init/deinit, the stream cache lookup, the **`expect`** (a continue's post-keep first position and bumped generation), **`step`** (the plan encoded and sent, the streams applied alike on rank 0, then the forward with the ring's hop or none) and **`beat`** (the keep-alive). The **`Link`** hop sends rows and, on rank 0, echoes the plan before checking the received rows against it. A recording binding walk covers an open forwarding one part with its ids and mode, a keep-alive and a close forwarding nothing, and the round count.

## Ported (Phase 3, four-hundred-third tranche of the synced census — the follower)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/driver.zig` (serve) | 25 | `crates/fabric/src/stage_driver.rs` (extended) | The follower's rounds: a plan received, passed back on the same round (so the last stage echoes it), decoded, its streams applied, and its rows forwarded with the ring's hop, until rank 0 stops the ring; a prompt round must carry one part and cuts are refused in v1. The `shapes` declaration joined the binding (the driver's limits come from it). A two-rank loopback walk runs a follower beside a Lead's round and its stop. The walk also caught a real ordering bug in the Lead: the round counter advanced before the wire send instead of after, as upstream's `defer` does.

## Ported (Phase 3, four-hundred-fourth tranche of the synced census — the flights)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/driver.zig` (pipe/issue/complete) | 120 | `crates/fabric/src/stage_driver.rs` (extended) | Rounds in flight on rank 0: the **`Flight`** record (the plan and ids sent, the echo and rows the inbox fills, the job handle and the held engine state), **`pipe`** (the depth bound, the flights allocated with their buffers, the inbox started over the ring), **`issue`** (the stream-not-flying rule, the plan encoded into the flight, the streams applied, the job posted before the plan leaves, the ring send and the engine's issue with the link), **`complete`** (the oldest flight: the engine's forward without a ring, or the inbox's echo check or the engine's completion), and the in-flight count. The `Held` state and its hold/unhold joined the binding, and the inbox gained a shared `wait_job`. A one-engine walk pipelines two rounds (no forward before the completion, a stream in flight refused, the completion forwarding once, then nothing in flight).

## Ported (Phase 3, four-hundred-fifth tranche of the synced census — the driver's fake engine)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/stage/driver_test.zig` (the fake and the first walk) | ~430 of 547 | `crates/fabric/src/stage_driver.rs` (test module) | The driver test's fake engine over the binding trait: a per-stream cache (layer states, length, last window, the rollback table), the layers mixing their index and the running state into every row, the embed/head/pack/unpack byte walks, the planted faults (a short range, a position-only rollback, no rollback), and the 13-round scenario (prompt chunks, windows kept 3/0/5/2, two streams, a keep-alive, closes). The first upstream walk runs it: the one-engine head bytes are 35 x hidden and a no-restore plant changes them. The remaining walks (loopback multi-rank rings, pipelined rounds, the echo sabotage) are the next units.

## Ported (Phase 3, four-hundred-sixth tranche of the synced census — the driver's ring and pipeline walks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `driver_test.zig` (the ring and pipelined walks) | ~120 of 547 | `crates/fabric/src/stage_driver.rs` (test module) | The multi-rank harness (`describe`, the threaded `ring_run`, `expect_ring`) and the pipelined helpers (`group`, `issue_group`, `piped`, `whole_piped`, `bad_echo`), plus the flights branch in `Lead::step` upstream has. **All seventeen walks pass under repetition** (eight consecutive runs of the ring-pipelined parity, previously failing 2 of 5): 2- and 3-stage rings give one engine's bytes, a planted fault changes them (a short range, a no-restore rollback, a dropped rollback refused by name with rank 0 ending, a misdescribed range refused at boot), one engine's streams are identical in 1, 2 and 3 groups, the pipelined rings at 1-3 rounds in flight, the pipelined refusals, and the echo sabotage. The walks caught three real port bugs (the follower's missing hand-back, the fake's plane strides, and the flight's echo buffer consumed by a move so its reuse refused the plan as too large). The pipelined ring's race was the shared ring: its crossing state is atomic now, so the inbox thread and the round's thread hold `&Ring` legally (the two `&mut` aliasing was undefined behavior).

## Ported (Phase 3, four-hundred-seventh tranche of the synced census — the RoCE guard)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/tp/roce_guard.zig` | 73 | `crates/fabric/src/roce_guard.rs` | Every RoCE post's bounds before the verb: the two-HCA stripe of a slot's padded bytes (each stripe's local/remote windows and its flag word), the never-raised 1 MiB write ceiling, and the layout checks (each stripe fully inside its slot and the registered region, each flag word in the flags' own region). Both upstream walks pass (the tiling over two HCAs with distinct flag words; the refusals for a post past its slot, a third slot, unpadded or empty posts, no HCA, an oversized write, and a short region).

## Ported (Phase 3, four-hundred-eighth tranche of the synced census — the TP runner's CLI)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/tp/gpu_cli.zig` | 71 | `crates/fabric/src/tp_gpu_cli.rs` | The runner's command validated before any driver, bootstrap or fate channel opens: the usage text, the eight bare commands, the failfast settings (victim, the three modes, the 50 default and optional hold, transport-only extras), and the twenty-one refused argument lists. Both upstream walks pass (every invalid list refused; every documented command and the failfast defaults).

## Ported (Phase 3, four-hundred-ninth tranche of the synced census — the mailbox layout)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `fabric/tp/mailbox_layout.zig` | 242 | `crates/fabric/src/mailbox_layout.rs` | The mailbox region for 2-8 ranks on one host: the control page, per-rank inboxes, page-aligned data slots, the LL slots (two ranks), the copy-engine flag page and slot (two ranks), the grid function (16 KiB blocks, a power of two), and every offset accessor (inbox, source order, flags by parity and block, slots). All six upstream walks pass, including the tiling property: every flag line and slot of every (rank pair, parity, block) appears once with no gap or overlap and the spans end exactly at the region's length.

## Ported (Phase 3, four-hundred-tenth tranche of the synced census — the index's portable names)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/checkpoint_index.zig` | 32 | `crates/core/src/checkpoint_names.rs` (the upstream walks added) | The index's portable name validation re-exports an already-ported module; its two walks (path and Windows device aliases excluded from a plain shard name, and each folder part of a shard name plain with no leading dot) now run against the port and pass beside its own.

## Ported (Phase 3, four-hundred-eleventh tranche of the synced census — the working-set release)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `platform/working_set.zig` | 14 | `crates/core/src/platform.rs` (`working_set`) | A released checkpoint step's pages leaving the working set on Windows (both bounds at SIZE_T max, the standby list keeping them), and nothing anywhere else, exactly the source's shape.

## Ported (Phase 3, four-hundred-twelfth tranche of the synced census — the FSR PLE rows)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/rows.zig` | 266 | `crates/core/src/fsr_rows.rs` (+ the reader's batched read restored) | PLE rows over immutable spans: the shard spans, the table checking every shard's uniform widths and slabs, the id locate, and **gather** (deduplicated sorted ids with the inverse map, contiguous same-shard runs coalesced under 1 MiB, queued 1024 at a time, each file sized once and rechecked before publication). The queued destinations are materialized by one split a slab, the tail kept, and reordered to queue order. All three upstream walks pass (the bytes, duplicate order and shard edges; the readMany batch with one size check before and after; more than one batch split with every byte landing). The reader's optional `readMany` is back in the trait, as upstream has it.

## Ported (Phase 3, four-hundred-thirteenth tranche of the synced census — the file identity)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `platform/file_identity.zig` | 128 | `crates/core/src/file_identity.rs` | Bounded fingerprints of serving code and kernel files: the stat-validated digest cache (an acquire spinlock over size/inode/mtime/ctime), the cached file hash, the streaming SHA-256 with its stop flag and its stamps re-checked across the read, the digest binding, and the running binary's identity. Upstream's walk passes (the cache hits then invalidates on rewrite, the running binary is stable, a stop ends the walk, an oversized file refuses). Core 263/0, clippy clean.

## Ported (Phase 3, four-hundred-fourteenth tranche of the synced census — the loop arithmetic)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/loop_arith.zig` | 2 | `crates/qwen35/src/loop_arith.rs` | The loop schedule's arithmetic choice (Qwen's BF16 dt_bias, the default; SenseNova's FP32 dt_bias with mHC streams), a walk pinning the default. The census's other two-line leaves are aliases or build stubs: the aliases are the same module paths where their targets are ported, and the `no_family` stubs are the workspace's per-crate structure (an unbuilt family has no crate to register).

## Ported (Phase 3, four-hundred-fifteenth tranche of the synced census — the FSR expert cache)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/cache.zig` | 203 | `crates/core/src/fsr_cache.rs` | Persistent expert addressing with CLOCK eviction over saturating use counts and explicit read/consumer ownership: the owned or borrowed GPU map, the slots with generations, the demand union leased before any victim is chosen, the reservations (a forecast's single sweep and its displaced expert), the ticket-validated publish/give-back/abort, and the occupancy. Two walks pin the reserve-publish-lease contract and a forecast's give-back (upstream carries none in the file).

## Ported (Phase 3, four-hundred-sixteenth tranche of the synced census — the top-k rows host rule)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cuda/topk_rows.zig` (host half) | 28 | `crates/cuda/src/topk_rows.rs` | The top-k rows launch's host rule: the shape (rows, row stride, picks), the wide 1,024-thread form chosen for one wave of rows over 4,096+ scores, and the i32 index checks (a nonzero k with a block's stride of room, the strides and rows inside i32). Upstream's walk passes; the `TopkRows` device struct rides the CUDA device tranche.

## Ported (Phase 3, four-hundred-seventeenth tranche of the synced census — the FSR expert arena's demand path)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/arena.zig` (the demand path) | ~150 | `crates/core/src/fsr_arena.rs` | The bounded expert slabs over the ported cache and reader: the slab checks (a stride dividing each slab, every expert span within its stride, files bounded), the file sizes validated once, the cache over an owned or borrowed map, and **demand** (the union protected before any victim, reserved in sorted order, read as one batch, published or all aborted, then every key checked resident). Two walks cover the demand union's reads and residency and the init refusals.

## Ported (Phase 3, four-hundred-eighteenth tranche of the synced census — the FSR catalog)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/catalog.zig` | 98 | `crates/core/src/fsr_catalog.rs` | Header-only spans for the routed experts and the PLE rows: the projection and component names, the expert spans a block a layer (the draft layer last) with per-component strides checked, the strides-only walk for locality tracing, and the PLE shards with their recipe checks and uniform rows. Upstream's expert walk passes (spans, strides, the draft layer's file) plus a PLE walk (a valid recipe, the width and shard refusals).

## Ported (Phase 3, four-hundred-nineteenth tranche of the synced census — the restore identity)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `sessions/restore.zig` | 39 | `crates/core/src/restore.rs` | The leader's restored-entry identity before any rank mutates its slot: the position and 16-byte key, the three signed wire words that keep the key's high bits, the decode refusing a short or negative position, and the check against a slot index (`Holds`). Upstream's walk passes.

## Ported (Phase 3, four-hundred-twentieth tranche of the synced census — the read-ahead worker module)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/arena.zig` (the forecast's worker) | ~80 | `crates/core/src/fsr_read_ahead.rs` | The read-ahead worker as its own module: the erased-pointer `Shared<R, C>` state (the source, slab pointers and lengths, the experts, the strides, the queued jobs, the sizes and io stats, and the `next`/`finished` atomics), the one-job worker batch, and the `ReadAhead` handle (start, finished, started, and a join that stops the queue, waits, and reports the started and finished counts). One walk over two queued reads proves the slabs land and the join waits. The arena wiring lives in the entry below.

## Ported (Phase 3, four-hundred-twenty-first tranche of the synced census — the FSR arena's forecast)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/arena.zig` (the forecast half) | ~70 | `crates/core/src/fsr_arena.rs` | The read-ahead worker wired into the arena: the forecast queue over the cache's single-sweep reservations (a full pool breaks, an already resident or pending expert is skipped), the worker's shared state built from the live source, slabs, experts, strides, queue, sizes, io and fresh atomics, and the settlement on **join** (unstarted reservations given back as cancelled forecasts, finished jobs published or aborted with the first failure, the worker's io merged). The adaptive `forecast_limit` is recorded as unported. A Drop joins a worker before the slabs it points into go away. A walk mirrors upstream `arena_test.zig`: an unknown expert before any reservation, then a forecast's published expert, both slabs' bytes, and a settled join; it was observed red without the settlement.

## Ported (Phase 3, four-hundred-twenty-second tranche of the synced census — the FSR plan's byte accounting)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/plan.zig` | 101 | `crates/core/src/fsr_plan.rs` | The expert cache's byte plan: **`Pool`** (the requested bytes, slots, stride, slabs, metadata and unused remainder, with `charged` = slabs + metadata), **`bytes`** (a GiB budget, refusing a non-finite, sub-byte or `2^63`-or-more value), **`pool`**/**`pool_of`** (every component's largest admitted stride with the nine-component affine alignment retained, `slots = min(requested / stride, keys)`, the union floor, the `i32` capacity gate, and the metadata: per-slot CLOCK slot + read ticket + map word, per-key span/size pairs, map, demand bits and generation, plus the worker stack), **`ple_rows`** (the code bits and scale bytes of a row, × maximum plus the 12 bytes of dedup/inverse/lookup ids), **`resident`** (the cold routed and PLE bytes leaving the charge as bounded storage replaces them), and **`forecast_jobs`** (the ahead queue's metadata). Upstream's walk passes (the slot spend and unused remainder, the misaligned stride, the too-small pool, the resident substitutions with the overflow, the budget edges and the PLE recipe refusal); the module is macOS-gated like the arena whose job layout it reads. |

## Ported (Phase 3, four-hundred-twenty-third tranche of the synced census — the FSR route trace)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/trace.zig` | 111 | `crates/core/src/fsr_trace.rs` | The complete actual-route observations: **`Sink`** (the writer whose error joins the trace's through `From<TraceError>`), **`Mode`** (decode/prompt/batch/mtp), and **`TraceOf<S, MTP_LAYERS, MTP_EXPERTS>`** (`Trace<S>` = one MTP stage, no expert override; a const-generic `0` stands for upstream's null because Rust const parameters cannot be `Option`). **`init`** writes the versioned header (layers with the MTP stages, experts, slot bytes, the hex checkpoint, the three per-mode layer index lists, and the MTP list with its optional expert bound), refusing a zero layer/expert/stride count. **`route`/`route_meta`** open a window with its begin event (the MTP window starts at the layer count), enforce the mode and layer order, bound every id by the mode's expert count, write the hit-including ids, and end the window after its last layer. A failure poisons the trace, and **`close`** refuses an incomplete or failed one. Upstream's walk passes (a JSON object per line, the repeated id kept, the closed-window count, the incomplete close, and the reordered route). |

## Ported (Phase 3, four-hundred-twenty-fourth tranche of the synced census — the FSR uncached file)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/file.zig` | 102 | `crates/core/src/fsr_file.rs` | The phase-one Metal cold storage: **`File`** over a raw descriptor (open read-only close-on-exec, a borrow of an already-open one, the size recorded at open, and closing on drop), **`measure`** (the end offset), **`bypass`/`require_cache_bypass`** (`F_NOCACHE` set to 1, the syscall injected so its exact command is pinnable, a kernel refusal an error), and the **`FsrReader`** impl (file 0 only, the size re-checked against the open's so a truncated file refuses with `CheckpointChanged`, positional `pread` retrying `EINTR`). Both upstream walks pass: the fake `fcntl`'s exact `(fd 7, command 48, value 1)` and its failure, and a real uncached fixture reading exact bytes then refusing a file truncated after open. |

## Ported (Phase 3, four-hundred-twenty-fifth tranche of the synced census — the demand union's release)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/arena.zig` (demand's errdefer) | ~15 | `crates/core/src/fsr_arena.rs` | The demand union's release on every error path after protection (arena.zig:204): the read half is its own method, and a refusal from a reservation, a batch read, publication or the final residency check releases the lease instead of leaving it to the next demand. A walk over a source whose first read fails pins it: the read failure is reported, the protected count is zero, and a direct protect then succeeds (observed red without the release: `current_count` 1). The conditional join (arena.zig:199-200) stays unported for Rust's `&mut` aliasing rules (ADR-033). |

## Ported (Phase 3, four-hundred-twenty-sixth tranche of the synced census — the FSR command owner)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/commands.zig` | 90 | `crates/core/src/fsr_commands.rs` | The command ownership for cold-storage cuts, generic over **`Metal`** (the command buffer whose clone is `retain` and drop is `release`, the encoder, the queue, the dispatch type with its serial default, and the compute/commit/wait/GPU-seconds/failure/end calls) and **`Fence`** (update/wait), upstream's comptime `M` and `anytype` fence. **`Commands`**: begin (one active asserted), wait (the GPU span charged, a failure surfacing), join (the pending buffer drained), pause (end, commit, join, wait, the first failure kept, reopen on a fresh buffer), overlap (a pending read refused, the fence updated, the cut buffer retained and committed, the new buffer opened, the fence waited), end (the actual buffer back, which can differ after a cut), abort (the encoder dropped, the readers joined), completed (the joined seconds, reset). Five walks (upstream carries none in the file): the pause's waits and reopen, the no-active refusals, the overlap's pending hold and its second-overlap refusal, a failure surfacing, and abort. The metal crate's instantiation waits on an owning command-pass redesign (ADR-034); no GPU behavior is claimed. |

## Ported (Phase 3, four-hundred-twenty-seventh tranche of the synced census — the FSR rolling aio queue)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/io_macos.zig` | 114 | `crates/core/src/fsr_io_macos.rs` | The bounded rolling asynchronous read queue over uncached descriptors: **`IoError`** (the read contract's, a failed read, and the mock's fallback-before-drain), **`Source`** (a descriptor plus the positional read the fallback drains with), **`Aio`** (prepare/submit/status/result over a defaultable control, and a wait that takes the controls and which are in flight where upstream passes a pointer list), **`read_many`** over **`Darwin`** (the control is the libc crate's `aiocb` -- the system header's own binding, so upstream's hand-written extern struct and its C ABI walk are not ported; one documented zeroing of the plain C struct), and **`group`**: the whole group validated before the first submit, up to nine controls submitted while the window fills, completed reads taken with their status and result, a short read finished synchronously, slots refilled while an earlier read is in flight, a suspend only when nothing completed, a refusal falling back to positional reads only after every submitted read drains, and the first failure returned after the drain. **`finish`** restores the rest of a short read, refusing zero progress or an over-long count. `Source` is implemented for the uncached `File`. All six upstream walks pass (five over the thread-local mock and the real uncached fixture), and the short-read walk was observed red without its completion. |

## Fixed (Phase 3, the fabric ring walks' port race)

The ring, inbox and driver walks chose a port by binding and dropping a probe listener, then bound it later; a parallel test could take it in between (`AddressInUse`, reproduced in 1 of 5 full fabric runs). `stage_fixtures::loopback_ring` now binds every listener first and reads its port back with `net::port`, so each peer names a port its listener already holds; all six sites use it. The ring's crossing state (`sent`/`received`/`broken`) was already atomic with `send`/`recv` over `&self`. After the fix: 8 of 8 full fabric runs and 20 of 20 pipelined runs pass.

## Ported (Phase 3, four-hundred-twenty-ninth tranche of the synced census — the command owner's upstream walk)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/commands_test.zig` | 91 | `crates/core/src/fsr_commands.rs` (tests) | Upstream's own walk for the command owner, mirrored exactly over a fake that records each buffer's opened/ended/committed/waited/failed state, reference count, and fence marks: a pause waits its buffer; an overlap marks the fence update before the cut's commit and the fence wait on the reopened buffer, whose commit is not waited; a failed cut buffer makes the next pause return `GpuFailed` after both buffers wait, with the cut buffer's references back to zero; abort; a concurrent-mode begin and pause; end returns the actual buffer (4); the caller's commit and wait do not count, so completed reports the four waited GPU seconds; and aborting an open encoder ends it without committing. The fake's clone is `retain` and its drop is `release`. Two port walks stay beside it (the no-active refusals and the overlap-in-flight refusal). |

## Ported (Phase 3, four-hundred-thirtieth tranche of the synced census — the trace's stage goldens)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/fsr/trace_stages_test.zig` | 70 | `crates/core/src/fsr_trace.rs` (tests) + `crates/core/fixtures/` | Upstream's three stage-trace walks, with its fixtures copied byte-identical (SHA-256 checked) from `zig/src/core/fsr/fixtures/`. The plan walk compares the five layout-independent fields of an 8 GiB Flash Next pool (requested, slots, stride, slabs, unused) against the golden; `metadata` is not compared because it counts the port's own `Slot`/`Job` layouts, where the fixture pins Zig's. The FlashNext trace walk pins the exact golden JSONL for 48 layers in every mode plus one MTP route, and the MTP walk pins the exact golden for three MTP stages with their own expert range (`windows == 2`) -- both byte-identical, so the header and event formatting agree with upstream exactly. The refusal walk covers the five missing/reordered/out-of-range cases and the zero and overflowing layer counts, with no bytes written. |

## Ported (Phase 3, four-hundred-thirty-first tranche of the synced census — the Metal owning pass)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `metal/command.zig` (encoder ownership) | -- | `crates/metal/src/owned_pass.rs` + `crates/core/src/fsr_commands_metal.rs` | The owning compute pass that closes ADR-034's gate (ADR-035): **`Pass`** keeps its retained command buffer alive, opens one compute encoder (the raw pointer kept under the buffer's ownership), hands out the borrowed **`Encoder`**, and ends on `end`/drop; **`Serial`** is the serial mode marker. `sync::CommandBuffer` exposes its system ref, and the **`Metal`** impl for **`MetalSurface`** binds the real queue, buffer, pass and dispatch, with **`Fence<Pass>`** for the Metal fence. A live GPU-gated walk pauses, overlaps and ends real command buffers. Core 290/0, metal 20/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-thirty-second tranche of the synced census — the MLX width table)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/mlx.zig:18-79` (the width half) | ~65 | `crates/core/src/quant/mlx_widths.rs` | The affine width table the direct-read widths sit on: **`Width`** (bits and group), the launched bit widths and groups, **`Config`** (the global width, overrides by exact key, and the same entries by canonical module so every spelling resolves) with **`width`** (exact key, then module, then global; a refused entry is `UnsupportedQuantization`) and **`add`** (an alias declaring a different width is refused), and **`detect`** over the checkpoint's `quantization` object (affine only; integral JSON floats are integers below 1e15). Four walks (upstream carries no test in the file): the global and every spelling of an override, conflicting aliases, a non-affine mode or unlaunched width, and a refused override. The tensor host/device/view/dequant halves of `mlx.zig` remain in their own modules and the later runtime tranches. |

## Ported (Phase 3, four-hundred-thirty-third tranche of the synced census — the family width table)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/widths.zig:1-78` (the table half) | ~88 | `crates/flashnext/src/widths.rs` | The per-module MLX widths over the new `quant::mlx_widths` table: **`launched`** (the kernel-readable bit widths and groups), **`Widths`** with **`init`** (the root object and quantization map into `mlx_widths::detect`, a refusal renamed `ConflictingAffineAlias`, a non-affine table `UnsupportedAffineMode`; then the plain modules: `false` or `{}` marks unquantized, a plain declaration contradicting a width or a width entry under an already-plain module refused), **`uniform`** (no overrides and no plain modules), **`of`** (canonical key first, unquantized modules as none, a half-declared width refused) and **`reads`**. Upstream's first two walks pass over the checked config fixture (mixed overrides under either prefix, aliases agreeing, a missing group refused, a plain module; conflicting spellings refused). |

## Ported (Phase 3, four-hundred-thirty-fourth tranche of the synced census — the shaped width check)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/widths.zig:74-77` (`shaped`) | ~4 | `crates/flashnext/src/widths.rs` | The module's stored matrix checked against its own width, never one inferred from the shapes: the width under any spelling (a half-declared one refused), a plain module as `UnquantizedAffineTensor`, the affine spec from that width, and the affine reader's shape proof over the three safetensors entries (the port's `Header` carries the entry's byte range). Upstream's third walk passes: an override-width tensor admitted (k = 128, two groups), the global width refused where a prefix-blind lookup would guess it, a module without an override read at the global width only, and a plain module refused. The Config-table `quantization` helper still waits on a widths handle in the config. |

## Ported (Phase 3, four-hundred-thirty-fifth tranche of the synced census — the width-table quantization helper)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/widths.zig:80-88` (`quantization`) | ~8 | `crates/flashnext/src/widths.rs` | A module's width for a path: the reader's table when one is given (its width under any spelling, a plain module as none, the affine spec from that width), else the config's own declaration under core's keys. The table is an explicit `Option<&Widths>` parameter rather than upstream's opaque pointer field on the config: the port's config owns no aliasable pointer. **`QuantizationError`** joins the table's, the spec's and the config's refusals. A walk (upstream has none for the helper): the table resolves an override and a plain module, refuses a half-declared one, and the config answers when no table is given. |

## Ported (Phase 3, four-hundred-thirty-sixth tranche of the synced census — the kernel variant text)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/variants.zig:12-22, 56-62, 86-99` (the host text half) | ~45 | `crates/flashnext/src/variants.rs` | The recorded any-width kernels at another width: **`Const`**, **`constant`** (the `constexpr int name = ...;` declaration exactly once, its value replaced and the rest of the text kept, else `KernelPatch`), **`variant_key`** (`|fsr`, `|ix`, then each constant; upstream's 512-byte stack buffer is an owned string with the same bytes), **`width`** (the two named constants, empty for the recorded 6/32) and **`four`** (WB/WG/SWB/SWG). The run-bound `table`/`patched`/`callAs`/`oneRow`/`experts`/`source` wait on the replay and Metal runtime. Three walks (upstream carries none in the file): the exact-once patch with the semicolon kept and missing/repeated/unterminated declarations refused, the key's flags and constants, and the width/four buffers. |

## Ported (Phase 3, four-hundred-thirty-seventh tranche of the synced census — the lane width host half)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/lane_w.zig` (the host half) | ~40 | `crates/flashnext/src/lane_w.rs` | The lane products' host-side arithmetic: **`split_k`** (the K slices fixed by shape alone: 32-column tiles, at most 8, staying under 1024 tiles while the 64-wide groups leave at least 8 per slice), **`row_block`** (whole 16-row tiles capped at 32), **`function_name`** (the kernel marker's name; upstream returns a sentinel copy, the port a slice) and **`column_maps`** (each run's columns to their members' fused columns, a member running to the next start in its run, and every fused column written exactly once). Upstream's first and third walks pass (the recorded SK table; the q/k/v/idx maps and a bad members table), plus the row tile and the function name. The run tables, kernel text patching and pipeline compilation wait on the replay and Metal runtime. |

## Ported (Phase 3, four-hundred-thirty-eighth tranche of the synced census — the lane kernel text)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/lane_w.zig:47-73` (`template`, `swap`, `source`) + `:33` (`Spec`) | ~30 | `crates/flashnext/src/lane_w.rs` | **`Spec`** (shape, width, row tiles, stride, map, tiled -- the default tiled) and the lane kernel's text: **`template`** picks the recorded `-lanes` twin (or the tensor-unit one) from the generated sources; **`source`** patches every recorded constant (TMR, N, K, SK, BITS, GS, TILED), widens the static assert, makes the sum loop group-sized, rewrites the store to the fused stride and column map (the two recorded store forms), adds the map buffer when mapped, and prefixes the FZ defines. A fragment must appear exactly once or `LanePatch`. Upstream's second walk passes whole over all **16** recorded lane texts: each at 3/64 with stride 13952 and a map or not, the constants and defines present, the map buffer counted, the old 32-wide sum gone, and the fma count unchanged. `pipeline`/`encode`/`launch`/`of`/`laneOf`/`touch` wait on the Metal and replay runtime. |

## Ported (Phase 3, four-hundred-thirty-ninth tranche of the synced census — the lane pack's pure half)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/pack_lane.zig` (the pure half) | ~60 | `crates/flashnext/src/pack_lane.rs` | The lane pack's host arithmetic: **`tile_weight`** (the lane pipeline's word permutation -- rows tiled `nt` at a time, a group's words innermost; upstream aliases the bytes as `u32`, the port reads and writes native-endian words to the same result), **`Run`** (one bit width's members, their smallest group, the rows), **`runs_of`** (runs by bit width in first-seen order, adjacent or not, members OR-ed, rows summed, group the minimum and capped at 64; empty or mismatched stacks, more than 16 members and a short output refused) and **`tiled`** (32 divides the rows). Upstream's first walk passes (the attention and GDN mixes, the regrouped 6/128, the 4/64+4/32 sharing, the uniform stack) plus the tiling rule and a direct word permutation; `Q`'s tensor handles, the scale pairing and the pack writer wait on the replay surface's formatted loads and the pack output shape. |

## Ported (Phase 3, four-hundred-fortieth tranche of the synced census — the lane pack writer)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/pack_lane.zig` (the writer half) | ~50 | `crates/flashnext/src/pack_lane.rs` | The lane pack's host writer: **`Part`** and **`Q`** (a checkpoint linear's three safetensors tensors with its rows, k, word width and spec, `part` selecting the bytes), **`pack_scales`** (group-major bf16 scale/bias pairs over the row-concatenated stack, native-endian reads of the tables), **`concat_part`** (the members' bytes in order) and **`put_run`** (one width's `.wq` tiled or left in MLX's layout, and its `.sbt`), with `LaneRowsNotFours` for rows that are not whole column pairs. The stack writer (`putLane`) waits on a regroup bridge into the widen module's view. A walk pins two members' concatenated words, the group-major pair order, the output names, dtypes and shapes, and the rows refusal. |

## Ported (Phase 3, four-hundred-forty-first tranche of the synced census — the lane stack writer)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/pack_lane.zig:135-190` (`putLane`, `putStack`) | ~56 | `crates/flashnext/src/pack_lane.rs` | The lane stack's writer over the widen module's regroup view: **`Member`** (the stored views a run packs, satisfied by the checkpoint's tensor handles and by the byte view -- the bridge `pack_lane::Q` -> `pack::Q`), the runs grouped from every member's spec and rows, each run's members regrouped to the run's group (the owned regroups outliving their views), `.rN` names when several runs, and the `.runs` table (bits, group, rows) written unless the pack is the uniform tiled 6/32; several runs also write `.members` (run, row in run, row in the fused output). **`PutError`** joins the grouping, packing and regrouping refusals, the lane's name logged. Upstream's second stack walk passes: the GDN stack's runs table [4/64 10240, 5/64 6192, 6/64 48], the ragged 5-bit run's words z then b, the 48-row run's own bytes, the members' fused places, and a 6/32 untiled lane carrying its table. |

## Ported (Phase 3, four-hundred-forty-second tranche of the synced census — the lane run tables)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/lane_w.zig:13-30, 155-201` (`Product`, `Wide`, `Lane`, `Six`, `recorded`, `of`, `laneOf`) | ~60 | `crates/flashnext/src/lane_w.rs` | The lane's handles and its run tables read from a pack: **`Product`** (a run's `.wq`/`.sbt`, n, k, bits, group, optional column map, tiled), **`Wide`** (the runs and the fused width), **`Lane`** with its recorded **`Six`** pair and **`recorded`** (a width-run lane refuses with `LaneNot6Bit32`), **`of`** (the `.runs` table as host u32s; none without it; a zero run width refused; each run's `.rN`/plain names loaded, k from the word bytes over rows x bits, and the mapped columns copied into a device buffer from the `.members` map) and **`laneOf`** (the runs, else the recorded pair). **`LaneIoError`** keeps the lane's and the runner's refusals apart. A GPU-gated walk writes a two-width lane and a tiled 6/32 lane, reads them back (runs, fused width, k, both maps, the recorded pair, the recorded refusal) and passes on this Mac. The pipeline compilation and dispatch wait on the Metal runtime. |

## Ported (Phase 3, four-hundred-forty-third tranche of the synced census — the lane Metal half)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/lane_w.zig:35-38, 82-93, 121-125` (`Cache`, `pipeline`, `encode`, `touch`) | ~45 | `crates/flashnext/src/lane_w.rs` | The lane's Metal-bound host half: **`Cache`** (compiled variants by spec), **`pipeline`** (the shape gate -- a zero or non-four width, or a tiling disagreeing with it, is `LaneShape` -- the cache hit, then the patched text compiled through `Library::from_source` with MLX options and the function's pipeline kept), **`encode`** (each run's spec built from the block and fused width, its buffers bound, the map at index 6 when mapped, and the threadgrid split over K), and **`touch`** (the recorded pair or every run's weights prefetched). **`PipelineError`** keeps the lane's and the compile's refusals apart. A GPU-gated walk compiles a 4/32 lane on this Mac, hits the cache on the second call, and refuses a width not in fours before compiling. The driver-bound `launch` waits on the replay runtime's encoder and pipeline-cache fields; no dispatch walk is claimed. |

## Ported (Phase 3, four-hundred-forty-fourth tranche of the synced census — the lane launch)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/lane_w.zig:114-119` (`launch`) + `replay.zig`'s lane cache | ~8 | `crates/flashnext/src/lane_w.rs`, `crates/flashnext/src/replay.rs` | The driver's lane launch: the role's skip class honored, every run encoded, and a barrier between runs unless serial. `Run` gains the lane pipeline cache (`wide_pipes`); the encoder stays a parameter and the cache is passed beside the run, because a compute pass borrows the GPU the run owns -- the split borrows are the Rust shape of upstream's single `*Run`. A GPU-gated dispatch walk launches one 4-column 4/32 run over 64 inputs with zero tables and inputs through the real kernel and reads a zero output (the plumbing: spec, buffer binding, grid, mdims); the exact arithmetic is upstream's golden lane test, not yet ported. |

## Ported (Phase 3, four-hundred-forty-fifth tranche of the synced census — the expert kernel patches)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/experts4.zig` | 252 | `crates/flashnext/src/experts4.rs` | The recorded expert kernels' exact 4/32 patches, the kernel text constants extracted byte-exactly from the upstream source: **`q4`** (every expert width 4 bits in groups of 32), **`halfApplies`/`half`** (the half-nibble code branch at the top of the lane loop, once), **`gateApplies`/`gated`** (the gate/up's row count from buffer 17 and its early return), **`indexed`** (each scale/bias read through a 16-bit index and the table), **`indexedGrouped`** (the grouped tile kernel's reads, four index hits), **`applies`/`balanced`** (the 640-input down with `down_rows_bal` before its kernel). Four upstream walks pass over the recorded sources (the balanced down only at 4/32, half nibbles once, every scale and bias indexed, the gate/up row count once); the grouped-kernel walk is replaced by a synthetic one because that kernel source is absent from the port. |

## Ported (Phase 3, four-hundred-forty-sixth tranche of the synced census — the row kernels' geometry)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/rows_w.zig` (the pure geometry) | ~20 | `crates/flashnext/src/rows_w.rs` | The row kernels' host-side width decisions: **`vpt`** (8 values a lane step at 6 and 8 bits, 16 else), **`rps`/`rps2`** (the simdgroup's output count -- 4/2/1 dividing n, or 2/1 at 8 values a step), **`nib`** (no nibble conversion below two rows, half on generation 15 and later, the exponent trick before), and **`sums_bytes`** (the MMA twin's block-sum scratch, one word a group a row). Four walks (upstream has no test file). The product over device buffers, the pipeline cache, the source and the encode wait on the Metal runtime. |

## Ported (Phase 3, four-hundred-forty-seventh tranche of the synced census — the loader's source assembly)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/variants.zig:133-143` (`source`) | ~10 | `crates/flashnext/src/variants.rs` | The loader's width and expert-layout transformations before compilation, chained over the already-ported pieces: every constant, then half nibbles (when applicable and the lanes allow), the balanced down, the gated gate/up, the index reads, and the slot patch for the gate or down when slotted. **`SourceError`** joins the text patch's and the slot patch's refusals. A walk takes both recorded expert texts through every transformation at 4/32 (one half mark, no direct scale read, the row count on the gate/up, the balanced calls on the down) and refuses a text without the constants. The run-bound `patched` (its key, variant cache, pipeline and resource ownership) still waits on replay's runtime model. |

## Ported (Phase 3, four-hundred-forty-ninth tranche of the synced census — the scale index's bind)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/scale_index.zig:10-20, 106-114` (`Key`, `keyOf`, `routed`, `bind`) + `replay_run.zig:78-80`'s fields | ~20 | `crates/flashnext/src/scale_index.rs`, `crates/flashnext/src/replay.rs` | The scale-index map's host slice: **`Key`** (a codes buffer's object identity and offset), **`keyOf`**, **`routed`** (the gate, up and down the expert kernels alone read), and **`bind`** (the shared projections' index and table into their scales' and biases' slots, the gate/up and down groups switched independently, a missing entry refused as `NoScaleIndex`). `Run` gains `sb_index`, the `sbix` map and `sb_pairs` (ADR-036's first fields), plus `release` (the owned buffer's drop). A GPU-gated walk binds the three shared projections from the map, leaves the routed ones, and refuses a missing entry. The map's build queue waits on the remaining runtime model. |

## Ported (Phase 3, four-hundred-fiftieth tranche of the synced census — the scale index's build)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/scale_index.zig:22-104` (`Set`, `build`) | ~45 | `crates/flashnext/src/scale_index.rs` | The index's construction: **`Set`** (an expert array, its widths, the tfq3 flag), the 4/32 gate/up and down spans collected into jobs, each projection's scale/bias tables read as host `u16`s and indexed by the already-ported `scale_pairs::index` into its index buffer, the fixed tables borrowed as exact arrays from heap vectors, and -- only when every job succeeded -- the table buffer written, the `sbix` pair and `sb_pairs` recorded, and the routed projections' stored scales and biases released and replaced by the index and table. An empty job list turns the index off; a too-many-pairs tensor turns it off with the warning (upstream's worker threads are a performance shape, the port runs the jobs in order). A GPU-gated walk indexes six 4/32 projections, checks the map, the pair count, the routed rewiring and the shared projections untouched. |

## Ported (Phase 3, four-hundred-fifty-first tranche of the synced census — the run-bound variant patch)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/variants.zig:33-54` (`patched`) + `replay_run.zig`'s encoder field | ~22 | `crates/flashnext/src/variants.rs`, `crates/flashnext/src/replay.rs` | The run-bound variant patch: the variant key (the index flag from `sb_index` over a recorded expert at 4/32, the slot flag from the caller while the FSR stream runtime stays unported), the cache hit, the source assembly at the device's nibble rule, the Metal library from the patched text with MLX options, and the pipeline kept in a cloned variant under the key. **`PatchedError`** joins the source assembly's and the compile's refusals. `Run` gains the encoder field as the owning Metal pass (`Option<owned_pass::Pass>`, filled by the driver tranche). A GPU-gated walk sizes the recorded expert down kernel, patches it with the index path on, asserts the half-nibble mark and the cache (the second call is the same `Rc`). |

## Ported (Phase 3, four-hundred-fifty-second tranche of the synced census — the hyper-connection widths and the tensor load)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/variants.zig:25-31, 124-129` (`table`, `hcOf`'s widths) | ~10 | `crates/flashnext/src/replay.rs` | `Hc` gains its optional `.widths` table (down and up as bit/group pairs) and `replay::hc_of` reads it when the pack has it: a tensor read into host `u32`s (`table`), four words into two pairs, any other count refused as `BadPackTable` (a new runner refusal). A GPU-gated walk writes a pack with one, none and a short widths table and pins the three outcomes. The same walk exposed and fixed a pre-existing overread: `Run::load` read the whole `max(64, len)` allocation at the tensor's offset instead of its `len` bytes, so a small tensor near the file's end hit EOF (and others silently read their neighbour); it now reads exactly the tensor. |

## Ported (Phase 3, four-hundred-fifty-third tranche of the synced census — the warm walks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/engine_warm.zig:10-46` (`role`, `hc`, `mtpHc`, `experts`, `lane`) | ~37 | `crates/flashnext/src/engine_warm.rs` | The warm walks that compile every kernel a checkpoint's widths need at load: **`role`** (a named role at every recorded row count, each patched at its constants), **`hc`/`mtp_hc`** (a hyper-connection's down and up at their width pairs), **`experts`** (gate/up and down at their four widths), and **`lane`** (a lane's runs at both row tilings through the lane pipeline cache). **`WarmError`** joins the patch and pipeline refusals. A GPU walk on this Mac seeds a probe role and compiles it at both widths of a hyper-connection (two cached variants), then warms a lane at both tilings (two cached pipelines). `all` waits on the model's warm-path width fields (ADR-036); the FSR stream's pool is unported, so the walks compile the un-slotted kernels. |

## Ported (Phase 3, four-hundred-fifty-fourth tranche of the synced census — the whole warm walk)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/engine_warm.zig:48-70` (`all`) + the model's warm-path width fields | ~22 | `crates/flashnext/src/engine_warm.rs`, `crates/flashnext/src/replay.rs` | **`all`**: every active layer's hyper-connections (ahc, mhc), its experts when not TFQ3, and its projection and output lanes; the mixer; the head and PLE lanes; the embedding and PLE lookup widths; and, with MTP, the three MTP hyper-connections, the MTP experts (when not TFQ3), the five MTP lanes and the MTP embedding. The model gains the fields `apply` fills (`Layer.xw`/`tfq3`, `Model.embed_w`/`has_mtp`, `Ple.w`, `Mtp.xw`/`tfq3`), defaulting empty at load (the loader reads the MTP head, so its production literal has `has_mtp` true). A GPU walk over the dummy model sets one width everywhere, seeds every role at one row, and pins one compiled variant. |

## Ported (Phase 3, four-hundred-fifty-fifth tranche of the synced census — the width application)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/engine_widths.zig:113-131` (`apply`, the host half) | ~19 | `crates/flashnext/src/engine_widths.rs` | The width chain's application: the width table built (and its validity checked) from the engine's own config, the model's per-layer TFQ3 flags, the index's text root, spelling, n-gram layout and table count, then **`readFor`**, the widths assigned into the model's warm fields (`Layer.xw`, `Mtp.xw` with MTP, `embed_w`, `Ple.w`), the whole **warm walk** run, and the uniform flag returned. **`Error`** gains the width table's and the warm walk's refusals. Two GPU walks over the checked config/index: the uniform 6/32 checkpoint keeps every recorded kernel (nothing warm, a uniform return), and a mixed declaration reaches the model (`embed_w` 8/64, not uniform). The prompt attachment (`prompt_w.attach`) remains unported. |

## Ported (Phase 3, four-hundred-fifty-sixth tranche of the synced census — the prompt weight registry)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/prompt_w.zig:14-60, 99-114` (the host half) | ~62 | `crates/flashnext/src/prompt_w.rs` | The prompt products' width records and registry: **`Pipes`/`Gathers`** (one width's dense, split-K, three gathers, two fused gate/ups and the index-reading gathers), **`Part`/`Weight`** (a fused member's rows and width; one width or members), **`Key`/`key`** (a buffer's identity and offset), **`Wide`** with **`wide`** (a weight's width when not the recorded 6/32, an unregistered one marked missed), **`of`** (a compiled width, else any with a miss), **`check`** (`PromptWeightWidthUnknown`), **`width`**, **`six`** and **`uniform_or`** (members of one width collapse). Upstream has no test file: two walks cover the registry's queries over a compiled dummy pipeline and the collapse. The qmmw kernel compile, `parts`, `hc` and `attach` wait on the qmmw kernel sources and the pipeline compile. |

## Ported (Phase 3, four-hundred-fifty-seventh tranche of the synced census — the qmmw compile)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/prompt_index_source.zig` | 37 | `crates/flashnext/src/prompt_index_source.rs` | The qmmw expert gathers reading scales and biases through the scale index: seven exact-once read patches (both K loops and every gather's row pointers), then the gather kernels' thread count reserved at 128. Upstream's walk passes over the recorded kernel (no direct read remains, a second patch refuses). |
| `families/flashnext/prompt_w.zig:62-85` (`pipeline`, `gathers`, `library`, `compile`) | ~24 | `crates/flashnext/src/prompt_w.rs` | The qmmw compile: the kernel body with the width defines, nax.h inlined for the device, the Metal library with MLX options, the dense and split-K pipelines, the three gathers and two fused gate/ups, and -- at 4/32 with the index -- the index-patched library's own gathers. `CompileError` joins the patch and compile refusals. A GPU walk compiles the recorded kernel at 6/32 and at 4/32 with the index. The qmmw kernel is upstream's `kernels/metal/prefill/qmmw_nax.metal`, copied byte-identically (SHA-256 checked). |

## Ported (Phase 3, four-hundred-fifty-eighth tranche of the synced census — the prompt registry fill)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/prompt_w.zig:87-119` (`need`, `put`, `parts`, `hc`) | ~28 | `crates/flashnext/src/prompt_w.rs` | The registry fill over the landed qmmw compile: **`need`** (a width's kernels compiled once into the registry), **`put`** (one weight recorded, the recorded 6/32 launching nothing, else every width of its members compiled), **`parts`** (a projection's `.parts` table as members -- rows, bits, group -- or none, the runner's refusals kept), and **`hc`** (a hyper-connection's up weight at its width, the down's split-K width compiled). `hc` is surfaced publicly while `attach`, its only production caller, is deferred on a whole-prompt fixture. Two GPU walks: a 4/32-down 8/64-up connection compiles both widths and records its up weight while a 6/32 one compiles nothing, and a written `.parts` table reads back as its members. |

## Ported (Phase 3, four-hundred-fifty-ninth tranche of the synced census — the prompt attachment)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/prompt_w.zig:122-146` (`attach`) | ~25 | `crates/flashnext/src/prompt_w.rs` | The prompt's weights at their widths: each layer's two hyper-connections, its expert slots (the TFQ3 or indexed ones only compiling a non-6/32 width, the rest registered), and its projection and output lane weights from their `.parts` tables; then the mixer's and MTP hyper-connections, the PLE lane, and the MTP projection/fce/fch; the registry kept only when something compiled (all 6/32 keeps every recorded launch). **`AttachError`** joins the fill's and the runner's refusals. `Prompt` gains the registry field and a crate-visible runner accessor. A GPU walk builds a whole prompt fixture: a width-bearing model compiles the down's 4/32 and up's 8/64 into the registry, and a 6/32 model leaves it none. |

## Ported (Phase 3, four-hundred-sixtieth tranche of the synced census — the width application's prompt attach)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/engine_widths.zig:128` (the `prompt_w.attach` call) | ~2 | `crates/flashnext/src/engine_widths.rs` | `apply` now takes the prompt and attaches its weights at their widths after filling the model's warm fields and before the warm walk (upstream's order). **`Error`** gains the attachment's refusal. The prompt fixture moves to a crate-test item shared by the prompt and width walks, and both `apply` walks build one: the uniform 6/32 checkpoint (nothing warm, a uniform return) and the mixed declaration reaching `embed_w`. |

## Fixed (Phase 3, the fabric crate's unsafe-op lint gate)

`cargo clippy -p tensorfold-fabric --all-targets -- -D warnings` is now clean: every unsafe operation inside an `unsafe fn` (or an unsafe extern call) in `mcdma_abi.rs`, `verbs_link.rs` and `verbs_qp.rs` is wrapped in its own `unsafe` block with a SAFETY comment (edition 2024's `unsafe_op_in_unsafe_fn`), and `stage_fixtures::loopback_ring` sits before the test module instead of after it. The fabric suite is 116/0 and `cargo clippy --workspace` is clean.

## Ported (Phase 3, four-hundred-sixty-second tranche of the synced census — the MLX scalar dequant)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/mlx.zig:239-273` (`dequant`) | ~35 | `crates/core/src/quant/mlx_dequant.rs` | The scalar oracle: MLX affine words and tables as fp32 `[R, K]` the way torch computes them (the product rounded, then the sum), widths 2 to 8. The tensor checks (two-dimensional words and tables, matching table shapes, `u32`/`i32` words, float tables that are not f64) refuse as `UnexpectedTensor`; k and the packed bit width come from the geometry's products; `scalarShape` bounds the elements; a code spanning two words is read as the little-endian pair, and the scale and bias at their dtype through `convert::load`. Upstream's two walks pass (the 4-bit low-nibble unpack, and 3- and 6-bit codes across words at their formula). `hostOf`, `reference` and the tensor/upload halves remain where they are not yet ported. |

## Ported (Phase 3, four-hundred-sixty-third tranche of the synced census — the MLX reference oracle)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/mlx.zig:205-237, 274-283` (`table64`, `elements`, `reference`, `hostOf`) | ~45 | `crates/core/src/quant/mlx_dequant.rs` | The fp64 scalar oracle beside the fp32 dequant: **`Host`** (the stored words and tables with their width), **`table64`**, **`elements`** (the rows with a stack's leading dimensions folded, times the groups and the group size), **`reference`** (the geometry's scalar shape over a rank-2 or rank-3 host, the table dtypes checked, the code read across words and multiplied by the f64 scale then added to the bias) and the test-only **`host_of`** over raw words and tables. Upstream's reference walk passes (the 4-bit low-nibble unpack, and 32 three-bit codes across words), and the two dequant walks now also assert the fp32 result against the fp64 reference, as upstream does. Core 297/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-sixty-fourth tranche of the synced census — the MLX host slices)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/mlx.zig:113-166` (`rows`, `bytes`, `halves`, `sliceRows`, `sliceCols`, `sliceStack`) | ~45 | `crates/core/src/quant/mlx_dequant.rs` | The host cuts over the ported quant slice: **`rows`/`bytes`**, **`halves`** (a fused embedding/hidden projection split along K, words and group tables alike, a width that does not land on a word boundary refused), **`slice_rows`** (spans of rows joined), **`slice_cols`** (one rank's whole groups, its words from the group width) and **`slice_stack`** (a rank's experts of a stack, the shared one on rank 0). The geometry is checked first, its refusal the cut's `UnevenSplit`; the cut bytes are the port's `slice::leak` view (upstream's arena owns them). Upstream's two walks pass (the halves' boundary and their exact words and tables; the column split's whole groups and the row split's rows), with the unported `view` arm of the second recorded. Core 299/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-sixty-fifth tranche of the synced census — the MLX device view)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/mlx.zig:180-203` (`Matrix`, `View`, `tableKind`, `view`; `Device` declared) | ~20 | `crates/core/src/quant/mlx_dequant.rs` | The projection's kernel view over the uploaded tensors: **`Device`** (the three `Buf`s and the width), **`Matrix`** (the three addresses, the tables' type and the width), **`View`** (N, K and the matrix), **`table_kind`** (f32/f16/bf16, else `UnsupportedTables`) and **`view`** (the geometry, the tables' matching dtypes, every address checked, then the matrix). Upstream's device arm of the slice walk now passes (an unadmitted group refuses), and a new walk pins the (N, K), addresses and table kind plus a null address, mismatched tables and an unread table dtype. `upload` waits on the uploader's device half. Core 300/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-sixty-sixth tranche of the synced census — the MLX upload)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/mlx.zig:175-178` (`upload`) | ~4 | `crates/core/src/quant/mlx_dequant.rs` | The checkpoint's words and tables on the device as stored (this format keeps its layout): the geometry checked first, then the three tensors through the `Uploader` trait, the width kept. A walk over a fake uploader pins the three buffers' metadata and the width, and a bad geometry refused before any upload. `mlx.zig`'s host and device halves are now ported except the remaining `matches`/`tables`/`read` forms tracked with their runtime. Core 301/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-sixty-seventh tranche of the synced census — the MLX table forms)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/mlx.zig:84-94` (`matches`, `tables`) | ~10 | `crates/core/src/quant/mlx_dequant.rs` | **`Source`** (the tensor registry the reader queries, as `quant::bf16::Source` already is), **`matches`** (an affine projection is one with a scale table beside its words), **`Table`** (a table tensor borrowed at a stored dtype or converted, the port's shape of upstream's arena-owned conversions), and **`tables`** (a matching stored pair borrowed whole, otherwise both widened to fp32). Two walks: the scale-table match, and the borrowed pair versus a mixed pair widened to fp32. `read` waits on the registry's width lookup and the pack's owned-table shape. Core 301/0 + 2, strict clippy clean. |

## Ported (Phase 3, four-hundred-sixty-eighth tranche of the synced census — the MLX packed read)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/mlx.zig:96-110` (`read`) | ~14 | `crates/core/src/quant/mlx_dequant.rs` | The affine projection as stored: the registry's weight, its declared width, the packed-word check (u32/i32 and rank two, then seen as i32), the scale and bias tables, the geometry, and the table pair (`Packed`, whose `host()` lends the dequant and reference their views). **`ReadError`** keeps the registry's, the geometry's and the widening's refusals apart, and the registry trait gains the width lookup. A walk over a packed registry pins the int32 words, the borrowed bf16 pair and the width, and a non-word weight plus an undeclared width refuse. `mlx.zig`'s host and device declarations are now all ported into the MLX modules. Core 304/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-sixty-ninth tranche of the synced census — the dense format)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/dense.zig` | 196 | `crates/core/src/quant/dense.rs` | The dense format: its id and decoder, the empty config (`detect` names nothing), the registry **`Source`**, **`Weight`** (a shared or fp32-widened weight as a `Cow`) and **`Host`**: **`matches`** (a float matrix with no scale table), **`read`** (widened), **`readStored`** (shared at bf16/fp16), **`rows`/`bytes`**, **`halves`**, **`sliceRows`/`sliceCols`/`sliceStack`** (tied to the source they share, unlike upstream's copies), the device tensor and **`upload`**. Upstream has no test file: five walks cover the match table, the widened and shared reads, the cuts' boundaries and the upload. Core 308/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-seventieth tranche of the synced census — the GPTQ rule matcher)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/gptq.zig:14-24, 182-216` (the constants, `Kind`/`Rule`, `regexMatch`) | ~60 | `crates/core/src/quant/gptq.rs` | The AutoGPTQ dialect's constants (4 bits, groups of 128, the symmetric zero nibble 7), its **`Kind`** and **`Rule`**, and the matcher shaped like Python's `re.match`: literals, `.`, escapes, `*` and `+` with backtracking, and a trailing `$`, anchored at the start. Upstream's matcher walk passes (the eleven rule cases plus the anchoring, escape and backtracking pins). The config admission, the stored tensors and the fp64 reference wait on the checkpoint and modelopt halves. Core 309/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-seventy-first tranche of the synced census — the GPTQ config)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/gptq.zig:26-179` (the config half) | ~80 | `crates/core/src/quant/gptq.rs` | The AutoGPTQ quantization_config after admission: **`Config`** (its rules) with **`quantizedDefault`/`quantized`** (the last matching rule decides, the default where none does), **`admit`** (the parsed JSON), **`config`** (the root and its text tower, a `quant_method` of gptq in any case), **`dialect`** (4 bits, groups of 128, symmetric, no act order, the gptq checkpoint format, the dynamic rules with their `+:`/`-:` prefixes, the matcher subset, each rule's own width, and the head stored), **`ruleMath`**, **`supported`** and the JSON field helpers, with **`Error`** (the dialect's or a JSON parse). `Rule` now owns its pattern. Three upstream walks pass: the field-by-field refusals with their exact reasons (24 cases), the no-block/head-alone/empty-rules/case-insensitive admission, and the last-rule-decides table. The stored tensors and the fp64 reference wait on the checkpoint half. Core 312/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-seventy-second tranche of the synced census — GPTQ's stored tensors)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/gptq.zig:218-326` (the checkpoint half) | ~70 | `crates/core/src/quant/gptq.rs` | The stored AutoGPTQ module and its fp64 reference: **`Host`** (qweight i32 [k/8, n], f16 scales [k/128, n], i32 qzeros [k/128, n/8] as the checkpoint's views), **`read`/`readWhy`** (the shape rule, the three fetched tensors, the symmetric zero point, and an act-order table refused), **`fetch`** (dtype, shape and byte count, a missing tensor named), **`zerosOff`**, **`elements`**, **`code`** (a nibble of a little-endian word), **`scale`** (the fp16 widened exactly), **`weight`** ((code - 8) * scale in binary64), **`sized`** and **`reference`** (row-major [n, k]). **`ReadError`** is the module's own set. A walk over a synthetic checkpoint reads a module, checks a code/scale/weight and the whole fp64 reference, and pins the bad-shape, missing-tensor and zero-point refusals. The `g_idx` and exact-reason walks remain with their fixture. Core 313/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-seventy-third tranche of the synced census — the format aggregator)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/quant.zig:46-127` (the read order, `Config`, `detect`, `Host`, `rows`, `bytes`, `read`, `readStored`) | ~55 | `crates/core/src/quant/aggregate.rs` | The format aggregator: the read order (dense, then MLX), a **`Registry`** trait that every format's source is derived from, the **`Config`** union (MLX, dense, bf16) with its width (only MLX answers, the others refuse), **`detect`** in read order, the **`Host`** union (MLX's owned `Packed`, dense's, bf16's) with **`rows`/`bytes`** dispatched, and **`read`/`read_stored`** (the first format whose match holds reads it, dense's stored read keeping bf16/fp16). **`DetectError`** and **`ReadError`** keep the refusals. Two walks: a registry with a float and an affine projection read by their formats with rows and bytes, no format refused, and the stored read; detection of an affine table with its width and an empty config's refusal. The module-conformance table is the Rust module tree's own shape. Core 315/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-seventy-fifth tranche of the synced census — the experts' rank slice)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/experts.zig:17-38, 320-336` (`Separate`, `Experts`, `Routed`, `Shape`, `sliceRank`) + `quant.zig:146`'s stack dispatch | ~40 | `crates/core/src/quant/experts.rs`, `crates/core/src/quant/aggregate.rs` | The MoE host types and the rank's expert slice: the routed stack split evenly (the shared expert not counted when it stands beside), both fused and down cut, the count one more on rank 0 when the shared one stacks, the beside-one kept on rank 0 alone, and the remap naming the rank's ids (-1 elsewhere, the stacked shared one last). The aggregator's **`slice_stack`** dispatches the union: the MLX cut rebuilt as an owning packed view (`Packed::from_host`), the dense cut converted to owned bytes (`Host::into_owned`) so it can replace its source, and bf16's cut recorded `Unsupported` (not ported); **`SliceError`** joins them. A walk pins both ranks' counts, shapes and remaps and an uneven refusal. `experts`/`routed`'s registry reads wait on the checkpoint surface. Core 316/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-seventy-sixth tranche of the synced census — the router rows)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/experts.zig:40-57` (`routerRows`) | ~17 | `crates/core/src/quant/experts.rs` | One router's rows `[R, D]` as fp32: a float tensor as stored (widened and loaded element by element), or an affine group table unpacked through the ported MLX dequant with its config width; the columns from the scale table times the group. **`RouterRows`** carries the data and shape, **`RouterError`** the registry's, convert's and dequant's refusals. A walk reads a float router exactly and an affine one at its unpacked width. `experts`/`routed` still wait on the helper chain (`sameWidth`, `part`, `side`, `separate`, `colsStack`). Core 317/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-seventy-seventh tranche of the synced census — the width helpers)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/experts.zig:82-85, 146-148` (`sameWidth`, `cols`) | ~6 | `crates/core/src/quant/experts.rs` | The two smallest helpers of the experts chain: **`same_width`** (the shared expert packs at the stack's width only when bits and group agree, the registry's width refusal kept) and **`cols`** (an MLX host's input columns: its group tables' columns times the group). A walk pins the agreeing and differing widths, the width refusal, and the column count. The tensor-layout helpers (`pair`, `stack`, `tableDtype`, `part`, `side`, `separate`, `colsStack`) and `experts`/`routed` follow. Core 318/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-seventy-eighth tranche of the synced census — the stack pair and table dtype)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/experts.zig:59-79, 122-129` (`Pair`, `pair`, `tableDtype`) | ~30 | `crates/core/src/quant/experts.rs` | The stacking preconditions: **`Pair`** (the routed stack's and the shared expert's tensor for one suffix), **`pair`** (the shared expert's leading unit row dropped, u32 words seen as i32, and the ranks/leading dims checked, the last dim too when the widths must agree, a mismatch refused by name) and **`table_dtype`** (the shared table dtype or fp32 when the pair disagrees or the kernels do not read it as stored). A walk pins the unit-row drop, the signed words, the shared bf16 and f16 tables, a mixed pair's fp32 fallback, and the named refusal. `stack`, `part`, `side`, `separate`, `colsStack` and `experts`/`routed` follow. Core 319/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-seventy-ninth tranche of the synced census — the fused expert stack)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/experts.zig:87-120` (`stack`) | ~33 | `crates/core/src/quant/experts.rs` | The fused tensor assembly: one expert's rows per source along N, the shared expert appended as expert E when asked, each source's bytes copied at its dtype or widened into fp32, the checked expert/row/byte counts, and the `[count, rows, rest]` shape (the port leaks the bytes into the caller's lifetime as its slice cuts do). A walk pins a two-source stack's shape, expert 0's rows (source 0 then 1) and the shared last row (each source's shared tensor), and a routed-only stack's shape. `part`, `side`, `separate`, `colsStack` and `experts`/`routed` follow. Core 320/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-eightieth tranche of the synced census — the projection part and its fused side)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/experts.zig:131-143, 150-153, 214-233` (`Part`, `part`, `colsStack`, `side`) | ~35 | `crates/core/src/quant/experts.rs` | **`Part`** (one projection's words, scales and biases as pairs), **`part`** (the three pairs read and checked against the width's affine geometry, a mismatch refused by name), **`cols_stack`** (the stack's input columns from its gate/up table columns and group) and **`side`** (the parts stacked per expert along N, the shared expert last when asked, tables at their shared dtype, into the aggregator's owning MLX host). A walk over a dedicated registry pins the checked part, its columns, a two-part fused side's expert count, and a width the stack cannot describe refused. `separate`, `experts` and `routed` follow. Core 321/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-eighty-first tranche of the synced census — the shared expert beside the stack)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/experts.zig:155-197` (`Side`, `sideShape`, `separate`, `joinHost`, `stackHosts`) | ~40 | `crates/core/src/quant/experts.rs` | The shared expert at its own widths: **`Side`** and **`sideShape`** (a projection's rows and columns as the fallback preflight reads them: its width, three tensors and the affine geometry), **`separate`** (every side present, gate and up one shape at the model's width, the down back from its gate's rows to the model width, the gate/up width agreement refused by name, and the gate/up joined), **`joinHost`** and **`stackHosts`** (rank-2 tensors of one row length concatenated along N). A walk over a dedicated registry joins gate and up into sixty-four rows, checks the down, and refuses a width off the model's and a missing side. `experts` and `routed` follow. Core 322/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-eighty-second tranche of the synced census — a layer's experts)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/experts.zig:235-289` (`experts`) | ~54 | `crates/core/src/quant/experts.rs` | `_experts`: a layer's E + 1 affine experts, the shared one last, gate and up fused per expert. The routed stack's up weight must exist (a legacy `qweight` is `UnsupportedQuantization`); the gate's presence decides gating; gate/up widths must agree; the shared expert's three widths decide whether it stacks in (all equal) or runs beside (`separate`); the parts are read and checked; the gate/up shapes must agree; the fused side and down are stacked with or without the shared expert, the count E + 1 when stacked and E beside, and the width/dims come from the tables. **`ExpertsError`** joins the source's set and the quantization refusal. A walk over a dedicated registry pins the stacked count, width, dims and fused rows, the unsupported legacy weight, and the gate/up width refusal. `routed` and the bf16 stack cut follow. Core 323/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-eighty-third tranche of the synced census — the routed experts)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/quant/experts.zig:291-318` (`routed`) | ~27 | `crates/core/src/quant/experts.rs` | `_routed`: the gate rows and the shared gate rows (the shared expert's gate last) as bf16 and widened once into f32 (the half's bits high), the row/column agreement with E + 1 by hidden refused by name, the experts read, and their count checked against E + 1 (or E + 1 beside when the shared expert runs separately). **`RoutedError`** joins the router's, the experts' and the source's refusals. A walk pins the three-by-two rows with the widened first word and the row-count refusal. With it, every declaration of `core/quant/experts.zig` is ported; the bf16 stack cut and the family reconciliation follow. Core 324/0, strict clippy clean. |

## Fixed (Phase 3, the aggregator's bf16 stack cut)

`aggregate::slice_stack`'s bf16 arm now dispatches to `bf16::slice_stack` (which the bf16 module already ported, returning its leaked owning host) instead of refusing `Unsupported`. A walk cuts a three-expert bf16 stack on rank 0 and finds the shared expert kept (two rows). Core 325/0, strict clippy clean.

## Fixed (Phase 3, the workspace's strict all-target clippy gate)

`cargo clippy --workspace --all-targets -- -D warnings` is now clean. The last two crates' edition-2024 unsafe-op lints are fixed with behavior-neutral edits: `cluster`'s `src_of` reborrow shim wraps its raw-pointer field reads in one documented unsafe block and `Link::new` its endpoint size read; `glm`'s service thread wraps its `Send` handoff, and its raw window/flag/link pointers become ordinary references (`&AtomicU32`, `&AtomicU64`, `&mut Link`) at the top, so the long loop's dereferences are safe calls. The workspace is 1479/0.

## Ported (Phase 3, four-hundred-eighty-sixth tranche of the synced census — the HC control source)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/hc_control_source.zig` | 39 | `crates/qwen4/src/hc_control_source.rs` | The planted contract faults over the HC kernel text: **`Control`** (production, nan, repeat, tail, sums) and **`source`** -- production unchanged; sums rewriting the accumulation once; otherwise the four output statements (SSP, NORMED, MIXED, A) each transformed exactly once (nan-guarded, repeat-added, or dead-tailed) and, for repeat, the three kernel arguments given the repeat control binding and the text packed through `metal_control`. **`ControlError`** joins the geometry edit's refusal and the pack's. A walk (upstream has no test file) pins every planted form and the refusal of a text without the statements. Qwen4 97/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-eighty-seventh tranche of the synced census — the PLE control source)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/ple_control_source.zig` (the Metal half) | ~28 | `crates/qwen4/src/ple_control_source.rs` | The PLE kernel's planted faults: the eight fault names, **`Control`**, **`stores`** (one store at its marker: the statement's span, its assignment split, and the nan-guarded or repeat-added `qwen4_ple_control` form, or a dead tail, applied exactly once), and **`metal`** (production unchanged; sums halving the four native reductions; the three stores; for repeat the two argument bindings and the pack; the helper prepended for nan and repeat). **`Error`** joins the geometry and pack refusals. A synthetic-text walk (upstream has no test file in the Metal half) pins every fault form and the refusal. The CUDA half waits on CUDA hardware. Qwen4 98/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-eighty-eighth tranche of the synced census — the QSA host adjoints)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/qsa_backward.zig` | 143 | `crates/qwen4/src/qsa_backward.rs` | The host QSA adjoints over fixed selection and token-major GQA caches: **`Scalar`** (the f32/f64 trait upstream's `scalar(T)` admits), **`Shape`** and **`Row`** (dense or sparse causal keys), **`backward`** (the geometry and length checks, disjoint outputs, the selection's uniqueness and causality, the finite inputs, the softmax with its max subtraction, and the dq/dk/dv accumulation over shared keys with the centered score adjoint) and **`gateBackward`** (stored context/sigmoid cuts, straight-through cast adjoints, the bounded stored sigmoid, and both outputs cleared on a non-finite adjoint), with the refusals as **`Error`**. Three walks: the adjoints against central slopes of the forward value, the gate's formula and bound refusal, and the shape/selection refusals (the alias case cannot be built in safe Rust, recorded). Qwen4 101/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-eighty-ninth tranche of the synced census — the QSA adjoint reference)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/qsa_backward_reference.zig` | 140 | `crates/qwen4/src/qsa_backward_reference.rs` | The independent binary64 loss and rounding-offset probes: **`Point`** (its tensors from a deterministic generator, the forward attention value, the scalar loss, a central-slope coordinate and the stored context/sigmoid with the forward's rounding offsets), **`bf`** (bf16 round-to-nearest-even), **`cast`** over a `FromF64` trait, and **`Error`** (the running worst absolute and relative error with the per-type tolerance). Four walks: the query slopes against the ported adjoints, the gate's analytic derivatives, the rounding offsets on and off, and the per-type tolerance. The fixture's random values use the port's SplitMix64 (Zig's `DefaultPrng` stream is not reproduced, recorded); the slopes-upstream-mutates-its-own-slice shape is the port's passed values. Qwen4 105/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-ninetieth tranche of the synced census — the QSA control source)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/qsa_control_source.zig` | 94 | `crates/qwen4/src/qsa_control_source.rs` | The QSA kernels' planted faults: **`Control`**, **`frontend`** (the normalization/rotary/pooling stores nan-guarded, repeat-added or dead-tailed, the repeat arguments on the prep and pool functions, the helper prepended, the pack; sums halving the two `simd_sum(x*x)`), **`scores`** (the dot halved, or the scaled score nan-guarded, repeat-added or dead-tailed, with the scores function's repeat argument and pack), **`selection`** (no sums; the nan guard, the dead tail, the three repeat-added key writes, the select function's repeat argument and pack), **`attention`** (the merge sum halved, or the output nan-guarded, repeat-added or tail-gated, with the merge function's repeat argument and pack) and **`Error`** (the geometry edit's, the pack's, or the selection's no-sums). A synthetic production text with every marker, function and reduction exercises every fault (upstream has no test file; the real generator's text source is not ported). Qwen4 106/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-ninety-first tranche of the synced census — the Nemotron config types)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/config_types.zig` | 35 | `crates/nemotron/src/config_types.rs` | The config refusal text (the port shares `core::modelopt::Why`, the same 320-byte cut) and the affine matrix **`Width`** (bits and group, the 4-bit kernels' 4/64 default) with **`four`** (the 4-bit kernels' width) and **`readable`** (2 to 8 bits but 7, groups of 32, 64 or 128). Two walks pin the default and the readable table. Nemotron 66/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-ninety-second tranche of the synced census — the Kimi shard header)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/kimi_k3/shard_header.zig` | 45 | `crates/kimik3/src/shard_header.rs` | The host admission of a shard's tensors before any device buffer: **`Entry`** (absolute offset, bytes, dtype, a three-dim shape and the rank) and **`Entries`** (by short name), **`short_name`** (the model's two prefixes), and **`parse`** (the header length checked, the data region eight-aligned, the header parsed under the `language_model.` prefix, each tensor's rank bounded, its dtype one of bf16/f32/u8, its dims into u32, its offset aligned and its short name unique), with **`Error`** for the refusals. A hand-built image walk pins the admission and every refusal (rank, dtype, duplicate, unaligned tensor, unaligned shard, short header). Kimi 7/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-ninety-third tranche of the synced census — the K3.1 config gate)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/kimi_k3/dsa_config.zig` | 111 | `crates/kimik3/src/dsa_config.rs` | The supported K3.1 release geometry, never falling back to dense K3: the prefix limit and its line, the indexer's geometry, **`parse`** (a K3.1 root without the DSA block refused; a text tower on another identity refused; the eight-key DSA block and every release constant checked -- integers, floats, strings and booleans -- with the layer sets required to be the every-fourth-from-4-plus-92 set and the KDA set its complement), and **`check_end`** (the prefix and reply against the limit). **`Error`** is the release's own set. Two walks over a generated valid config: the admission and each named refusal (identity, missing block, wrong shape, bad layers), and the context limit's boundary. Kimi 9/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-ninety-fourth tranche of the synced census — the safetensors names)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/kimi_k3/core_safetensors.zig` + `core/safetensors.zig:9-14` (`headerSize`) | ~10 | `crates/kimik3/src/core_safetensors.rs`, `crates/safetensors/src/safetensors.rs` | The family's safetensors names are core's own reader re-exported once (`DType`, `header_size`, `parse_header_prefix`, and the checkpoint index's names), so a program linking core owns the file once. `header_size` is newly ported with its cap (a hundred million bytes) and is now used by both image parsers (which had the file bound but not the cap) and by the Kimi shard header. A walk pins the cap and file bounds; the alias's own walk resolves each name. |


## Ported (Phase 3, four-hundred-ninety-fifth tranche of the synced census — the GLM-DSA config)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/glm_dsa/config.zig` | 161 | `crates/glm/src/dsa_config.rs` | GLM-5.3's shape from config.json and one Mac's share of it under TP: **`Config`** (the released defaults, the full-indexer layer bitset, the rank) with its shape and share arithmetic (`isMoe`, `qHead`, `localHeads`/`head0`, `localHalves`/`half0`, `localDense`, `vocabPart`, `indexFrom`), **`parse`** (the model type, the fields, the default rope, the indexer types exactly one a layer and within the cap, layer 0 full, the MTP layer full, the optional eos list, the plain/sigmoid/shaped gates), **`split`** (the TP divisibility) and **`Error`**. Upstream's walk passes (the indexer pattern and one Mac's share), plus a parse walk over a generated config pinning the shape, the MTP bit, the eos count and the foreign-model, rope and shape refusals. GLM 46/0, strict clippy clean. |

## Ported (Phase 3, four-hundred-ninety-seventh tranche of the synced census -- the qwen27 attention sync)

The qwen27 attention block is synced to upstream as one atomic change (ADR-038):

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/attention_plan.zig` (the revision delta) | ~141 | `crates/qwen27/src/attention_plan.rs` | The fine-chunk constants and `chunkFor`, `Share`, `Geometry`'s `fuse_chain`/`solo_prompt`/`wide_prompt` and `promptRows`, the chain detection with the fused/solo row limits, the limit word (meta 9), the per-row chunked `ca`/`cb`, the four node words (depth, stream, chunk key, merge base), the `mates`/`pairs` with `pair`/`join`, and every consumer's stride. `MAX_STREAMS` is 128. Two old pinned walks are updated to upstream's revision-agnostic expressions. |
| `kernels/metal/qwen27/attention_mpp.metal` | -- | `rust/kernels/metal/qwen27/attention_mpp.metal` | Copied byte-identically from upstream (SHA-256 `0703617767...`): masked variants, `NW = 4` node reads, non-finite checks, the new meta offsets and the host-supplied `Q27_G`. |
| `families/qwen27/attention_plan_masks.zig` | 43 | `crates/qwen27/src/attention_plan_masks.rs` | The test check: whether the prefix kernel has a key in its range some live row of the tile must not see, over the tiles' streams, chunks and node chunk keys, both the narrowest and widest chunk. A walk pins a chain masking and a single row not. |

Gate: qwen27 126/0, workspace 1500/0, strict all-target clippy clean. `Geometry::check` still admits only the 24/4 target (upstream also admits the one-Mac shapes, which need the host's `Q27_G` prepend); that is the recorded remainder.

## Ported (Phase 3, four-hundred-ninety-eighth tranche of the synced census -- the qwen27 group defines)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/attention_plan.zig:55-60` (`check`) + `simd_attention.zig:98-103` (`grouped`) | ~12 | `crates/qwen27/src/attention_plan.rs`, `crates/qwen27/src/simd_attention.rs`, `crates/qwen27/src/decode_round.rs` | The geometry check now admits upstream's shapes -- the GQA group 6 or, on one Mac, 32/2, 16/4 or 16/2 -- and the attention library is compiled behind the KV-group defines the kernel reads (`Q27_G` the group, `Q27_KVH` the KV heads), taken from the model config at the one build site. A walk pins the defines before the body. The qwen27 walks pass (127/0), the workspace is 1501/0, and strict all-target clippy is clean. |

## Ported (Phase 3, four-hundred-ninety-ninth tranche of the synced census -- the Bolt config)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/config_bolt.zig` (+ `config.zig`'s `Moe`, `latent_max_experts`) | 70 | `crates/nemotron/src/config_bolt.rs`, `crates/nemotron/src/config.rs` | The Nemotron-H Puzzle (Bolt) checks: **`device`** (a Bolt refuses tensor-unit chips), **`EXPERT_TILE`**, **`offTile`** (the first MoE layer off the router gemv's row tile), **`shapes`** (the 74B-A9B geometry, every MoE layer's experts within the latent maximum and its width whole 128s, an off-tile layer named and refused) and **`puzzle`** (the block configs: a type a layer, each MoE layer's own experts and width, one top-k enforced, the aggregates kept as the maxima). The config gains the per-layer **`Moe`** array, **`bolt`** and **`latent`**, and the `BoltNeedsRowKernels` refusal. Two walks: the shape/device gate with the off-tile and short-width refusals, and the puzzle blocks filling the per-layer shapes with a second top-k refused. Nemotron 68/0, workspace 1503/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundredth tranche of the synced census -- the Nemotron Metal limits)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/limits.zig` | 16 | `crates/nemotron/src/limits.rs` | The Metal round's position arithmetic without device dependencies: the reserved window words (16), lanes (64) and fallback window (2^18), **`positions`** (the window or fallback plus the lanes and one), **`reported`** (the window, or the allocation less the reserved words) and **`check`** (a non-empty prompt and prompt + reply + the window inside the allocation, else `PromptTooLong`). Three walks pin the reservations, the reported values and the boundary. Nemotron 69/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-first tranche of the synced census -- the served context)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/serve_context.zig` | 24 | `crates/qwen4/src/serve_context.rs` | The explicit context request kept over a backend's smaller default: the CUDA default (8192) and **`choose`** (no request: the smaller of the trained count and the default; zero: the trained count; a positive count itself; a negative or unrepresentable one refused through the fields' problem). A walk pins every branch. Qwen4 106/0, strict clippy clean. |

## Ported (Phase 3, five-hundred-second tranche of the synced census -- the rounding envelopes' walk)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/rounding_bound.zig:32-42` (the walks of `neg`, `mul`, `div`) | -- | `crates/qwen4/src/rounding_bound.rs` (tests) | The rounding-bound arithmetic was already ported as the `Neg`, `Mul` and `Div` trait impls; this adds their walk: the product's error covers each factor's scaled by the other plus their product, the quotient's the numerator's over the denominator's lower bound, a denominator that may be zero gives an infinite error, and a negation keeps it. Qwen4 106/0, strict clippy clean. |

## Ported (Phase 3, five-hundred-third tranche of the synced census -- the QSA norm reference)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/qsa_norm_reference.zig` | 130 | `crates/qwen4/src/qsa_norm_reference.rs` | The independent binary64 RMS and rotary node: **`Part`** (query, key, index, pool) over the fixed geometry, **`Fixture`** with **`make`** (the projected inputs sized per part, bf16 values from a stress pattern or a deterministic generator, unit scale tables, the rope frequency table, the position words, the planted non-finite sentinels) and **`compute`** (the per-row RMS norm with the reciprocal square root's error, the scale multiply, the interleaved rotary pair with the sine/cosine envelope, and the bf16 store), with **`trig`** and **`sum`** (the error envelope at the accumulator and order). Three walks: every part's finite rows with non-negative errors, a reordered sum inside the combined error, and the non-finite sentinels reaching the output. The random values use the port's SplitMix64 (recorded). Qwen4 109/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fourth tranche of the synced census -- the QSA norm contract's host half)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/qsa_norm_contract.zig` (the host half) | ~20 | `crates/qwen4/src/qsa_norm_contract.rs` | The case's host side over the norm reference: its depth (256), the shape admission (one to 128 rows of the served 24/4 heads), and the values it hands the contract -- the reference values and their magnitudes, the error bounds, and a simulation at another accumulator and order. The `Case`'s kernel, gates and backend rig are the device half (a `ct.gates.Kernel` over a backend's `Rig`/`bind`/`launch`). Two walks: the admission table, and the handed-over values with a simulation reproducing the fixture. Qwen4 111/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fifth tranche of the synced census -- the QSA scores fixture)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/qsa_scores_contract.zig` (the fixture half) | ~45 | `crates/qwen4/src/qsa_scores_contract.rs` | The scores case's host side: the **`Fixture`** (rows of four query heads over 128 dims, pooled keys of the blocks, the complete counts) with **`make`** (bf16 fills: ones for the non-finite case, the integer stress pattern, a deterministic random else; the planted pooled sentinels) and **`reference`** (each head's f64 dot over the two bf16 tables, its magnitude accumulated, the IEEE max-number ReLU, the four heads summed and divided by sqrt(128)). Upstream's walk passes: an exact-integer stress proves the F32 sums across every reduced order while F16 and BF16 accumulators lose them. A second walk pins the sentinels and a finite random fill. The `Case`'s kernel and backend rig are the device half. The random values use the port's SplitMix64 (recorded). Qwen4 113/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-sixth tranche of the synced census -- the QSA select fixture)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/qsa_select_contract.zig` (the fixture half) | ~80 | `crates/qwen4/src/qsa_select_contract.rs` | The selection case's host side: the token and block constants and the signed NaN/zero table, the numeric total order (**`before`**: score descending, NaNs by sign then payload, zeros by sign, the earlier block on a tie), and the **`Fixture`** with **`make`** (per row the live end and whole blocks, the sentinel past them, the stress, non-finite and random fills with the planted specials, and the expected ids: the top blocks' tokens in block order then the incomplete tail, untouched where a row has too few blocks). Two walks: the order's signs, payloads and indices, and a long row's emitted count and tail with a short row left untouched. The `Case` kernel and backend rig are the device half; random values use the port's SplitMix64 (recorded). Qwen4 115/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-seventh tranche of the synced census -- the QSA attention fixture)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/qsa_attn_contract.zig` (the fixture half) | ~76 | `crates/qwen4/src/qsa_attn_contract.rs` | The attention case's host side: the served geometry and scale, the **`Fixture`** with **`make`** (the query/key/value bf16 tables, the sparse doubling, the stress pattern of exact powers and residuals, the planted non-finite value columns, the selected ids and per-row counts), **`evaluate`** (each head's independent binary64 attention through the ported `attention_ref`, with its tolerance) and **`simulate`** (the equal-score average at an accumulator and order, refused off the stress fill). Two walks: the evaluated slots finite with non-negative tolerances, and the simulation's refusal plus its mean under equal scores. The `Case` kernel and backend rig are the device half; random values use the port's SplitMix64 (recorded). Qwen4 117/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-eighth tranche of the synced census -- the PLE contract's host half)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/ple_contract.zig` (the host half) | ~20 | `crates/qwen4/src/ple_contract.rs` | The PLE case's host side over the ported reference: the two served geometries admitted over one to 128 rows (256 hidden by 2 streams, 5120 by 4), the tiny dense configuration overridden by the reference shape, and the values, magnitudes, error bounds and a simulation at another accumulator and order that the case hands the contract. The `Case` kernel, gates and backend rig are the device half. Three walks: the admission table, the configuration's fields, and the handed-over values. Qwen4 120/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-ninth tranche of the synced census -- the native HC contract's host half)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/hc_native_contract.zig` (the fixture half and host methods) | ~95 | `crates/qwen4/src/hc_native_contract.rs` | The native HC case's host side: the **`Fixture`** with **`init`** (the geometry, op and call, the sized bf16 inputs -- f32 norm weights -- with the stress and non-finite fills and the mix pattern), the per-element **`input`** and the independent **`reference`** for the four ops (a sum of squares over 256-key tiles at the accumulator and order, the RMS norm over the stream partials, the mixed streams' sigmoid product, and the scalar activation), plus the case's **`count`** (f32 for a sum, bf16 otherwise), **`bounds`** and **`intervals`** from the activation's range. A walk covers every op's finite reference and non-negative magnitudes, the activation's interval bracketing, and the bounds. The `Case` kernel and backend rig are the device half; random values use the port's SplitMix64 (recorded). Qwen4 121/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-tenth tranche of the synced census -- the Qwen3.5 layer pattern)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/qwen35_layers.zig` | 113 | `crates/core/src/qwen35_layers.rs` | Qwen3.5's attention-layer pattern from a text config, one rule for `layer_types` and `full_attention_interval`: the interval as absent, unset (null, 0, false) or every n-th (a positive whole number, float or integer, up to 2^32), **`read`** into the layer flags (the list's own kinds when given -- full or linear, another kind unsupported -- checked against a given interval, else every interval-th layer with the default 4), and **`every`**. **`Error`** names the key at fault, a contradiction both. All five upstream walks pass (the default and named intervals, the malformed-interval table, the unset-interval list, the agreement and its contradiction, and the layer-type refusals). Core 330/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-eleventh tranche of the synced census -- the Qwen3.5 config rules)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/qwen35_rules.zig` | 195 | `crates/core/src/qwen35_rules.rs` | What a Qwen3.5 text tower must declare for the kernels, as named rows each backend's column reads: **`Error`** (one word a refusal), **`Backend`** (CUDA, Metal 27B/2B, HIP), **`Read`** (skip, optional, required), **`Want`** (a text or flag, 0/1 taken for a flag only where the backend does) with `holds`, **`Columns`** by backend, **`Row`** and the six-row table (activation, output gate, attention gate, attention bias, linear-attention state, mamba state), **`numericFlags`** (HIP only), **`check`** (the first read row absent when required or wrong), **`TIE_READ`** and **`tied`** (the tower's key, then the root's, untied when absent, a non-flag or disagreement refused). All three upstream walks pass (every backend's row-by-row acceptance and refusal, the empty tower and numeric flags, the tied head's sources and disagreements). Core 333/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-twelfth tranche of the synced census -- checkpoint EOS)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tokenizer/eos.zig` | 158 | `crates/core/src/tokenizer/eos.rs` | The validated checkpoint EOS ids shared by family runners and the HTTP tokenizer: **`Policy`** (nested ids, the most, required) with the served and Qwen 3.5 rules, the refusal words, **`appendId`**, the internal gatherer (an id below the vocabulary and once, the policy's and the fixed buffer's bounds, null documents, root then text_config when the root gave none, then generation's, a required set refused when empty), **`collect`** into a fixed buffer, **`vocabulary`** (the model's declared size bounding the tokenizer's), **`resolve`** and **`merge`**. Upstream's two walks pass (the declared pad merged but never inferred; the nested fallback and every invalid id form refused before casts), plus the Qwen 3.5 policy's nesting, bound and fixed-buffer refusals. Core 336/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-thirteenth tranche of the synced census -- the Qwen3.5 config checks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/config_checks.zig` | 229 | `crates/qwen35/src/config_checks.rs` | What a Qwen3.5 config must declare for the HIP engine: **`layers`** (each layer's kind from the shared rule, bounded by 128), **`Mrope`** and **`mrope`** (three sections filling half the rotary width, interleaved), **`defaultRope`** (any scaled rope refused), **`maxPosition`** (positive, else 262,144), **`computes`** (the rules at HIP), **`Sizes`** with **`heads`** (zero refused by name) and **`products`** (even groups and every host product fitting 32 bits), and **`eos`** (the Qwen 3.5 policy into a fixed buffer, root then tower then generation), all with **`Error`** joining its own words to the rules' and layer pattern's. All six upstream walks pass (the computed parts and their refusals, the end ids, the size products, the layer kinds, mrope and max position, the rope scaling). Qwen35 17/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fourteenth tranche of the synced census -- the drafter's acceptance prior)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/draft_prior.zig` | 4 | `crates/qwen35/src/draft_prior.rs` | The DFlash2 drafter's acceptance before a stream has its own, one table for the CUDA and HIP engines: fifteen probabilities by depth (a block of sixteen but its pending row). A walk pins the length, the unit range and the strict fall with depth. Qwen35 18/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fifteenth tranche of the synced census -- the safetensors header options and the mapped shard)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/safetensors.zig:82-137` (`ParseOptions`, `parseHeaderOptions`) | ~30 | `crates/safetensors/src/safetensors.rs` | The header parse with options: the prefix filter (none: all), an unsupported dtype or rank left out or refused, each kept entry's shape product and offsets checked against the data region, and overlapping data ranges refused (`OverlappingTensors`, mapped to the Metal loader's offsets disagreement). A walk is upstream's shard one (a rank-six tensor and an unknown dtype omitted, refused by default, the prefix filter, and an overlap). |
| `families/qwen3_5/weights/shard.zig` | 96 | `crates/qwen35/src/shard.rs` | One safetensors file mapped read-only: **`Shard::open`** (the file mapped, its header length checked, the entries indexed with the unsupported layouts omitted), **`get`** by name as a tensor view, and **`release`** (a no-op off Linux; the port's Linux page advice is deferred to the CUDA machine). The mapping unmaps on drop. A walk writes a shard with a readable tensor and a rank-six one, maps it, reads the tensor's exact bytes, finds the high-rank one absent, and keeps the bytes after a release. Qwen35 19/0, the workspace 1541/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-sixteenth tranche of the synced census -- the ModelOpt declaration)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/config.zig:15-37` (`isModelOpt`, `declaresModelOpt`) | ~20 | `crates/qwen35/src/weights_config.rs` | Whether a checkpoint declares ModelOpt's own formats, at the root's `quantization_config` or in the quantization map: `quant_method` modelopt, a `producer.name` of modelopt, `quant_algo` NVFP4 or MIXED_PRECISION, or any `quantized_layers` entry NVFP4 or FP8. Two walks pin every declaration, an unrelated table, and the root-versus-map routing. The rest of `weights/config.zig` waits on `core/modelopt.zig`'s recipe admission and the family config's helpers. Qwen35 21/0, strict all-target clippy clean. |

## Fixed (Phase 3, the workspace's Linux build)

The first Linux build (on the Ubuntu machine, Rust 1.98) found the port's gating errors, now fixed: `libc` is a Unix-wide dependency of core rather than macOS-only (its socket and mapping calls are), the pure modules `fsr_arena`, `modelopt` and `norms_ref` are no longer macOS-gated, the Metal-only modules (`affine_mm`, `frags`, `hc`, `hc_activation_metal_impl`, `hc_pointwise_metal_impl`, `lane_projection`, `moe_route`, `owned`, `weight_only_metal_impl`) and the macOS-specific `paced_read` are, and the `fsr_trace` plan walk is gated with the plan it reads. `cargo check` and `cargo test` of `tensorfold-core` and `tensorfold-safetensors` pass on Linux (288 + 8 walks), and macOS is unchanged (core 336/0, workspace check passing).

## Recorded (Phase 3, the profile and qwen35-config base)

`core/profile.zig` (315 lines: the switch enum, the reviewed entry table, the environment-first lookup) and the qwen35 family config (584 upstream lines against the port's 359, with `Spec`/`geometry` and the checks) are the next bases; they re-sync whole before the weights chain (ADR-039). Nothing is half-ported.

## Ported (Phase 3, five-hundred-nineteenth tranche of the synced census -- the switch registry)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/profile.zig` | 315 | `crates/core/src/profile.rs` | The reviewed switch metadata and the environment-first lookup: the **`Switch`** enum (70 names, CamelCase variants keeping their exact environment names), the **`Class`**, **`Syntax`**, **`Scope`**, **`Member`** and **`Entry`** records with their matching/differing/served rules, the family sets, and the **71 reviewed rows** converted exactly from the source text (their families, backend scopes, syntax, report values, members, companion switches and prose). **`entry`**, **`resolve`** (a present value wins byte for byte), **`get`/`given`** (blank reads as unset), **`value`**, **`registered`** (a grouped row by its members, never its synthetic id) and **`lookup`**. Five walks: the registry's invariants (every switch a row, no stable defaults, disjoint scopes -- upstream's comptime checks), the name registration, the report semantics by syntax, the environment-first rule, and `served` following `on_with`. Core 341/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-twentieth tranche of the synced census -- the Qwen3.5 Spec half)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/config.zig:263-383` (`Spec`, `declared`, `textTower`, `pickObject`, `isTied`, `geometry`, the JSON helpers) | ~120 | `crates/qwen35/src/spec.rs` | The family config's Python-Spec half, added beside the port's 2B `Config`: **`Spec`** (the model, expert, rope and layer fields, the full-attention bits, mrope and max position) with **`full`**, **`keyWidth`** and **`valueWidth`**; **`declared`** (a Qwen3.5 dense or sparse model type, the tied head readable), **`textTower`** and **`pickObject`** (Python's `or` semantics), **`isTied`**, and **`geometry`** (the MoE gate, the head count before division, the per-head width and partial rotary with its bounds, the theta, the checked products, the layer pattern, mrope, the default-rope refusal and the position cap). **`Error`** joins its own words to the shared rules' and the checks'. Upstream's sample walk passes (the whole Spec, its widths, theta, eps, bits, group, mtp layers, tied head and layer bits), plus a refusal walk (foreign model, bad JSON, missing field, zero rotary). Qwen35 23/0, the workspace 1550/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-twenty-first tranche of the synced census -- the Qwen3.5 config parse reconciled)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/config.zig:87-124` (`parse`) | ~38 | `crates/qwen35/src/config.rs` | The 2B admission now takes upstream's own steps: the tied head through the shared rule (`qwen35_rules::tied` at Metal 2B, a root-level copy agreeing) and the rules' check, the layer pattern through `qwen35_layers::read` (so `layer_types` may be absent and the interval decides) with the 2B schedule enforced from it, and any scaled rope refused (`config_checks::defaultRope`). The dims table no longer duplicates the interval. The port's `Config` was already upstream's two fields (`context`, `tied`) -- the family file's extra lines are the Spec half landed at port-t520 -- so ADR-039 is now closed on the host side. Qwen35 23/0, the workspace 1550/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-twenty-second tranche of the synced census -- the tensor table)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/table.zig` | 425 | `crates/qwen35/src/table.rs` | The tensor table over a checkpoint's shards and the shard-set bookkeeping: **`Table`** (the shards, the stripped-name map with the later file winning a repeat, the used flags, the strip prefix, the quantization table, the widen and ModelOpt modes) with **`open`**, **`release`** (mapped pages by key prefix), **`has`**, **`hasMtpNorm`**, **`get`** (marked used, a missing name logged), **`peek`**, **`skip`**, **`unused`** (the first five named outside tests), **`keys`** and **`width`** (the tensor's own MLX width under either spelling, else the global); **`Files`** with **`list`** (the model's shards apart from the MTP side files, sorted), **`indexed`** (the weight map's backbone and head shards, one classification rule) and **`mtpSource`** (the side files, then the model shards, a first norm deciding, a bare head refused); the MTP norm names, **`MtpSource`**, **`textBytes`**, **`deviceBytesAt`**, **`deviceBytes`**, the head's byte count, the loaded/device-size/widened rules (an E4M3 table widened to BF16, a norm, `A_log`, `dt_bias` and conv to F32), the side collector and the case-insensitive MTP name rule. **`Error`** joins the config's, the shard's, the directory's and its own. Walks: upstream's name walk, the model/head file split with the index and the side head's norm, and the table's stripping, used tracking, skipping, keys and per-tensor width. Qwen35 26/0, the workspace 1553/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-twenty-third tranche of the synced census -- the loader's host shapes)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/host.zig:7-38, 100-162` (the data half) | ~95 | `crates/qwen35/src/host.rs` | What the loader hands the GPU, still on the host: **`Projection`** (the aggregator's MLX, dense and BF16 hosts, or the stored FP8) with **`rows`/`bytes`** dispatched, **`read`** over the aggregator's registry, **`StoredFp8`** (E4M3 codes and the one scale tensor) with its rows and bytes, and the layer shapes (**`DenseMlp`**, **`Linear`**, **`Full`**, **`Body`**). A walk reads a dense and an MLX projection through a registry and counts a stored FP8's bytes. The slice dispatches (`halves`, `sliceRows`, `sliceCols`) and the MTP head struct await the aggregator's ownership design; the layer structs' arena/deinit fields are Rust's own ownership. Qwen35 27/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-twenty-fourth tranche of the synced census -- the host slice dispatches)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/host.zig:49-98` (`halves`, `fp8Halves`, `sliceRows`, `sliceCols`) | ~50 | `crates/qwen35/src/host.rs` | The projection's cuts by its format, each half owning its bytes: MLX rebuilt as an owning packed view, dense converted owned, BF16's own leaked cuts, and the stored FP8's contiguous code halves sharing one leaked scale. **`SliceError`** joins the quant slice's uneven split to the MLX cut's geometry; the FP8 format has no row or column split. A walk cuts a dense projection in halves and by rows and columns, halves an MLX one and an FP8 one (sharing the scale), and refuses an odd FP8 K. Qwen35 28/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-twenty-fifth tranche of the synced census -- the layer slicing)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/slicing.zig` | 124 | `crates/qwen35/src/slicing.rs` (+ `host`'s `Mlp`/`Layer`) | The tensor-parallel cuts of a loaded layer: **`localSpec`** (the rank's heads, key and value heads, the vocabulary checked whole, at least one KV head), **`segments`** (each segment of a concatenated output split evenly), **`kvSpan`** (whole KV heads, or one head kept by its query ranks when there are fewer heads than ranks), **`vocabRows`**, **`mlp`** (the dense gate/up rows and down groups, or the routed experts' rank slice) and **`layer`** (a full layer's q/k/v rows, KV spans and o columns; a linear layer's qkv segments with its conv, z, a/b and their tables, out columns). **`Error`** joins the uneven split, the KV-head refusal and the MLX cut's geometry. The host gains the `Mlp` union and `Layer` shape. Both upstream walks pass (a KV head kept by its query ranks, the non-whole refusal), plus a segments/local-spec walk. The `layer` walk needs a whole-layer fixture and is the next unit. Qwen35 31/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-twenty-sixth tranche of the synced census -- the whole-layer slice walk)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/slicing.zig:61-87` (`layer`, walked) | -- | `crates/qwen35/src/slicing.rs` (tests) + `spec`'s test sample | The whole full layer cut on a rank: q's rows halved from the doubled projection width, k and v's KV spans, o's column groups, and the dense MLP's gate/up rows and down groups -- every projection's shape checked after the cut. The shared `Spec::sample()` test spec rides it. Qwen35 32/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-twenty-seventh tranche of the synced census -- the projection reads)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/projection.zig:21-76` (the shared-format half) | ~45 | `crates/qwen35/src/projection.rs` | The loader's tensor reads over the table: **`float`** (a floating tensor widened to fp32 -- borrowed when already f32, else owned, keeping the source's data lifetime), **`centred`** (torch's `1 + w` RMS weight in fp32), **`squeezed`** (HF's `(channels, 1, kernel)` conv weight as `(channels, kernel)`) and **`conv`** (the bf16 layout squeeze, the unsanitized middle unit refused, the rank checked) and **`halves`** (the fused projection's two halves). **`Error`** joins the table's, the conversion's and its own refusal. `projection` itself waits on `core/modelopt.zig`'s `algo`/`read`. A walk reads a bf16 tensor as f32, centres it, squeezes a conv weight and refuses a non-conv rank. Qwen35 33/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-twenty-eighth tranche of the synced census -- the ModelOpt recipes)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/modelopt.zig:9-11, 14-58, 131-165` (`Recipe`, `Recipes`, `recipeOf`, `pair` and the JSON helpers) | ~75 | `crates/core/src/modelopt.rs` | The ModelOpt recipe set beside the reason record: the NVFP4 and csf0 groups, the eight **`Recipe`** kinds, **`Recipes`** (the module map and mixed flag) with **`of`** (the longest declared module under a tensor's dotted name) and **`has`**, the JSON **`object`/`text`/`int`** helpers, **`pair`** (a two-element integer array), and **`recipeOf`** (each algorithm's group, block, encoding and code map deciding its recipe -- NVFP4 with csf0 or csf_32x2, NZ5 with its named map, W4A16, MXFP8, the two FP8 kinds, a code map beside another algorithm refused). Two walks: the fifteen classification cases and the dotted lookup. Qwen35 and GLM's config admission now have the base they read. Core 343/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-twenty-ninth tranche of the synced census -- the ModelOpt admission)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/modelopt.zig:78-127, 172-207` (`singleFormat`, `admit`, `admitRecipes`, `nvfp4`, `block`) | ~80 | `crates/core/src/modelopt.rs` | The checkpoint's recipe admission over the recipe set: **`block`** (the root's or text tower's ModelOpt `quantization_config`), **`singleFormat`** (FP8 passes; else the NVFP4 check), **`nvfp4`** (the algorithm and every config group's 4-bit float weights in groups of 16, each refusal naming what it found), **`admit`** (one stored format), and **`admitRecipes`** (the single format's empty set, or a mixed-precision table's module recipes, an unnamed one refused by module). **`Error`** is NotModelOpt, UnsupportedQuant or a parse. Two walks port upstream's: other formats and missing blocks refused by name (with the lowercase NVFP4 admitted), and a mixed table's named modules with an unnamed one refused. Core 345/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-thirtieth tranche of the synced census -- the family ModelOpt reads)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/modelopt.zig:14-36, 55-76` (the algorithm detection and the stored FP8 read) | ~35 | `crates/qwen35/src/weights_modelopt.rs` | The family's ModelOpt face over the core admission: the NVFP4 group, the **`Algo`** pair, **`algo`** (the tensors beside a weight: a second scale is NVFP4, one scale FP8, none neither -- the 320-byte name bound kept), and **`fp8`** (E4M3 `[N, K]` weights with one finite f32 scale, a zero/infinite/NaN scale or an E4M3 NaN code refused by name, the codes kept as stored for the product kernel). **`Error`** joins the table's and the refusal word. Two walks: the algorithm table, and the stored read with its scale and code refusals. The NVFP4 read waits on a table-as-store bridge (the core reader asks by shared reference, the table marks used through `&mut`). Qwen35 35/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-thirty-first tranche of the synced census -- the table-as-store bridge)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/{table,host,modelopt}.zig` (the store shape and the NVFP4 read) | ~25 | `crates/qwen35/src/{table,host,weights_modelopt}.rs` | The table's used flags move behind a `RefCell`, so `Table::get`/`skip`/`unused` are shared reads -- upstream's `*const Table` shape -- and `Table` implements core's `Store`. The family **`read`** is then whole: a ModelOpt NVFP4 projection through the core reader, or the stored FP8. **`Projection`** gains the NVFP4 host (rows/bytes dispatched) and the slice dispatches cut it, owning their bytes like the others. A walk reads a tensor through the store by shared reference and sees it marked used. Qwen35 36/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-thirty-second tranche of the synced census -- the whole projection)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/projection.zig:60-71` (`projection`) | ~12 | `crates/qwen35/src/weights_modelopt.rs` (+ the table's registry impls) | The whole projection: ModelOpt's own algorithm when the tensors name one (the NVFP4 or stored FP8 read), else the shared readers -- a bf16 chat checkpoint's projections read as fp32 dense, a ModelOpt checkpoint's text layers dense while its vision tower keeps rocBLAS, a plain bf16 as stored, and the aggregator otherwise. The table now implements the aggregator's `Registry` and bf16's `Source` too, all shared reads over the interior used flags. `Error` joins the table's, dense's, the aggregator's and bf16's. A walk reads a bf16, an MLX affine and a ModelOpt FP8 projection from three tables. Qwen35 37/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-thirty-third tranche of the synced census -- the loader config and the checkpoint's reads)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/config.zig` (the `Config` itself) | ~60 | `crates/qwen35/src/weights_config.rs` | The HIP loader's configuration: the Spec, the quantization table, the ModelOpt flag, the tied head and the end ids, with `read` (config.json and the optional generation_config.json) and `parse` (the text tower, the quantization object, ModelOpt's admission first, then bf16 or the shared formats, the width, the geometry, the generation document, the end ids and the tied head). `Error` joins the Spec's, the checks', ModelOpt's and its own quantization/JSON/IO words. |
| `families/qwen3_5/weights/checkpoint.zig:10-40, 226-290` (the names and the tensor reads) | ~55 | `crates/qwen35/src/checkpoint.rs` | The loader's tensor names (MLX's or HF's, chosen by the embedding, refused when they disagree with bf16) with `modelOptExpertsWhy` and the mixed-dtype scan, and the reads: a projection or float under a base, a trunk norm (centred at bf16), a conv weight, the routed expert stack (a separate shared expert refused), the MLP (routed or dense) and the width. `Error` joins the family's, the table's, ModelOpt's and the projection's. Two walks: the name choice and its refusals, and the centred norm read with a clean mixed scan. |
| `core/quant/aggregate.zig` | -- | `crates/core/src/quant/aggregate.rs` | The Config is now `Clone` (the loader keeps it beside the table it opens). |

The `Checkpoint` struct's own methods (`open`, `embed`, `head`, `layer`, `release`, `unused`) and the MTP head follow. Qwen35 39/0, strict all-target clippy clean.

## Ported (Phase 3, five-hundred-thirty-fourth tranche of the synced census -- the checkpoint struct)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/checkpoint.zig:42-221` (the `Checkpoint` methods, the MTP head aside) | ~110 | `crates/qwen35/src/checkpoint.rs` | The loaded checkpoint over the table, host, projection and loader config: **`open`** (the config, the ModelOpt expert refusal, the shards by index for bf16 or by listing otherwise, the main table with its ModelOpt flag, the names chosen and refused, the mixed-dtype scan, the MTP source), **`spec`**, **`text`**, **`embed`** and **`head`** (the vocabulary checked), **`finalNorm`**, **`release`** (the layer's or the embedding/norm/head pages, then one working-set trim), **`layer`** (a full or linear body from its named tensors) and **`unused`** (the vision tower and a tied head scoped out). A walk builds a checkpoint over a synthetic shard, reads its linear layer, embedding and head, refuses an index past the layers, and finds nothing unused. The MTP head waits on `host::Mtp`. Qwen35 40/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-thirty-fifth tranche of the synced census -- the MTP head's shape)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/host.zig:164-193` (`Mtp`) + the owning conversion | ~30 | `crates/qwen35/src/host.rs` | The MTP head's tensors (the two fc norms and projections, q/k norms and four projections, the final norm, an optional head, input/post norms, an optional MLP and the gated flag) with the arena and io Rust's own; the side table is not kept because the head's tensors own their bytes. **`projection_static`** gives every projection format an owning form (MLX rebuilt, dense converted, bf16 and NVFP4 copied, FP8's weight and scale copied), and `host_static` does the same for an MLX host. Qwen35 40/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-thirty-sixth tranche of the synced census -- the MTP head read)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/weights/checkpoint.zig:183-214, 315-361` (`mtp`, `readMtp`, `uncenter`) | ~70 | `crates/qwen35/src/checkpoint.rs` (+ `host`'s owning conversions) | The MTP head: **`mtp`** (the bf16-declared head refused, the source selected at open, the side table opened and checked for a first norm and for leftovers, the head read from it or the main table, the main table's `mtp.` keys skipped once the head has its own), **`read_mtp`** (the Qwen3 shape with `pre_fc_norm_embedding`, or the Flash Next one with a fused `fc` split in halves, the attention and MLP under `mtp.layers.0.`, a routed or dense MLP, the optional head projection), and **`uncenter`** (norms averaging under 0.5 gain the 1 the MLX conversion bakes away). The head's tensors own their bytes, so the side table is dropped after the read; `routed_static` and `aggregate_static` join `projection_static`. A walk reads a whole Qwen3-shape head from the main shards, checks the uncentred norm, and finds no head without a source. Qwen35 41/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-thirty-seventh tranche of the synced census -- the loader index)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/loader.zig` | 24 | `crates/qwen35/src/loader.rs` | The weights chain's module index: the configuration (the weights loader's), the projection helpers, the Spec, the checkpoint, host, shard, slicing and table modules, and the central `Config`, `Spec`, `Checkpoint` and `Table` types. A walk resolves each re-export (the ModelOpt check, the checkpoint prefix, the shard and slicing types). Qwen35 42/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-thirty-eighth tranche of the synced census -- the attention scratch layout)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/attention_memory.zig` | 23 | `crates/qwen27/src/attention_memory.rs` | The allocation geometry prompt admission and the attention scratch owner share: **`Limits`** (the geometry and the round's rows, streams, keys and shared-prefix flag -- upstream's `anytype`, named) and **`Layout`** with **`init`**: the tiles from rows and the GQA group, the chunks from the keys or the fine-chunk floor, the prefix scratch only when shared, the tail chunks and tree rows, and the seventeen buffer sizes (meta, nodes, paths, caches, the indirect grids). A walk sizes a shared-prefix round and a tree round. Qwen27 128/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-thirty-ninth tranche of the synced census -- the joined attention library)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/simd_attention.zig:82-110` (`library`, `joined`) | ~18 | `crates/qwen27/src/simd_attention.rs` (+ the decode round using it) | The attention library's text assembly (the glue, kernel and io, the prompt part on the tensor-unit path, the M5 rewrite otherwise) moved out of the decode round, and **`joined`**: the Q27_JOIN switch, then the KV-group defines over the library. The paged and prompt-twin parts ride the paging tranches. A walk pins the switches' lead and the prompt part. Qwen27 129/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fortieth tranche of the synced census -- the attention join)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/attention_join.zig` | 25 | `crates/qwen27/src/attention_join.rs` | The Q27_JOIN pipelines: **`pipelines`** compiles pack_b, the tail and the two merges from a joined library, and **`build`** skips the join for tensor units, a group past eight or an off switch (`TF_QWEN27_JOIN`, exactly 0 or 1, on by default), else builds the joined text and compiles it. **`Error`** joins the compile's message, the source's, the shape's and the switch's. A GPU walk compiles the four pipelines at the served group (6) on this Mac and checks the two skips. Qwen27 130/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-forty-first tranche of the synced census -- the tied head)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/tied_head.zig` | 18 | `crates/qwen27/src/tied_head.rs` | The tied head's rule: the switch's name, the embedding and stored-head module names, **`module`** (the stored head when untied, the embedding when tied, a stored one beside a tied config refused as `TiedHeadInCheckpoint`) and **`bytes`** (the load-time repack: codes plus a scale and bias a group). Two walks pin every branch and a 1000-word 4-bit repack. Qwen27 132/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-forty-second tranche of the synced census -- the prompt sizing and projection schedule)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/quant_schedule.zig`, `prompt_rows.zig` | 56 | `crates/qwen27/src/quant_schedule.rs`, `crates/qwen27/src/prompt_rows.rs` | The projection schedule (`longPrompt`: one dispatch a projection only on an Ultra with tensor units; `longKey`: prompt rows past the register rows on such a chip) and the prompt frame's capacity (`requested`/`requestedModel`: 2,048 on gen 17 or a looped M3, 512 elsewhere, 1,024 routed; `frameRequested`: an override or routed chunk as is, else raised to the plan's rows; `override`: only 16 to the frame's rows in steps of 16). Upstream's two schedule walks pass plus a sizing walk for each. Qwen27 136/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-forty-third tranche of the synced census -- the round fingerprint)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/round_fingerprint.zig` | 21 | `crates/qwen27/src/round_fingerprint.rs` | The identity of the exact row plan held between verify and keep: a SHA-256 over the rows' ids, slots, feed and draw positions and firsts, then each window's start, taps, parents and conv lookups, in their native bytes. A walk pins determinism and sensitivity to a changed id. Qwen27 137/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-forty-fourth tranche of the synced census -- the server's small leaves)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/cached_tokens.zig`, `gguf_refusal.zig`, `clock.zig` | 22 | `crates/server/src/{cached_tokens,gguf_refusal,clock}.rs` | The engine's cached-token count clamped to its prompt (one value for the reply, its done line and the counter); the GGUF serving refusal by a path's extension in any case; and the monotonic clock in nanoseconds (a process base) and seconds. Three walks pin the clamp, the extension match and the monotonic seconds. `chat_delta` and `thinking_reserve` wait on the reply-text delta and the engine request the port does not have yet. Server 225/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-forty-fifth tranche of the synced census -- the server's wait reasons)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/wait_reason.zig` | 39 | `crates/server/src/wait_reason.rs` | One reason for every wait, the fixed code a client keys on and the words it reads: the wait record with the restarting, loading and failed-reload waits, the still-unloading problem text, the capacity codes (busy, unavailable, memory pressure), the bounded sets, the OpenAI-shaped body (message, server_error type, null param, code) and the Anthropic-shaped one (overloaded type, no code), and the reload reason from a problem. Two walks: both bodies parse as JSON with the code and message (the Anthropic one without a code) and the reason mapping. Server 227/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-forty-sixth tranche of the synced census -- the serve flags and the parallel count)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/cli_parallel.zig`, `server/cli_flag.zig` | 39 | `crates/server/src/cli_parallel.rs`, `crates/server/src/cli_flag.rs` | The `--parallel` parser (`parallel`: "auto" is eight, a number clamped to one to 4,096, a non-number none; `parallelFixed`: a number that parsed, never "auto") and the serve flag's shape (`Kind`: value, store-true, append; `Flag`: its name, kind, choices, whether this binary honours and advertises it, the honoured subset, and whether the value is a path -- the default advertised and non-native). Two walks pin the count's parsing and clamping and the flag's default shape. Server 230/0, strict all-target clippy clean. `cli_fsr` waits on the FSR options struct. |

## Ported (Phase 3, five-hundred-forty-seventh tranche of the synced census -- the tool string marks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/tool_string_marks.zig` | 33 | `crates/server/src/tool_string_marks.rs` | The marks a tool string's splitting leaves, restored: each `\0{i}\0` becomes `quoted[i]` as replacing i in turn would, a malformed or out-of-range mark left as text, and two marks sharing a NUL resolved to the lower index first then the leftmost (one text pass after sorting the marks). Three walks pin a plain mark, the malformed forms and the shared-NUL resolution. Server 233/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-forty-eighth tranche of the synced census -- the tool closers and the read budget)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/tool_closers.zig`, `server/http_deadline.zig` | 82 | `crates/server/src/tool_closers.rs`, `crates/server/src/http_deadline.rs` | The namespaced tool-call closers found in one pass by lowered name and searched forward only (a name's bytes, the shared-NUL-free map read at the first lookup), and the read budget that belongs to a whole head or body: the policy's default milliseconds and rate, the budget's head (idle or not), its arrival, its body and the declarations extending the original deadline by the bytes at the rate, the wait the lesser of the idle budget and the time left, refused past the deadline. Two walks pin the closers' forward search and the budgets' arming and extension. Server 236/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-forty-ninth tranche of the synced census -- the query parameters)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/query.zig` | 66 | `crates/server/src/query.rs` | The request path's query parameters decoded as form fields are: the named value after the `?` (empty without `=`), a repeated name refused, the key compared decoded without allocating (a malformed escape never matches), `+` a space and `%XX` a byte with a bad escape or hex digit refused, the value borrowed when nothing was escaped and copied otherwise, and pydantic's boolean words in any case. Two walks pin the values, the repeat and the malformed escapes, and the boolean table. Server 238/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fiftieth tranche of the synced census -- the video budget)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/video_budget.zig` | 59 | `crates/server/src/video_budget.rs` | The byte budget for one in-progress clip: the limit, the used bytes and the exceeded flag, with the child allocator's checks kept -- a take only within the room (marking exceeded), a resize checked only when growing (a shrink always passes), and a free given back. Rust's allocator trait is nightly-only, so the child allocation itself is Rust's own (recorded). Two walks pin the take/refuse/free and the growth check with the no-underflow room. Server 240/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fifty-first tranche of the synced census -- the slide metrics receipt)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/slide_metrics_types.zig` | 65 | `crates/server/src/slide_metrics_types.rs` | The fixed-panel receipt schema and the audit's hard targets: the output digest, a row's kind and judged classes, the running counts (checked, byte-equal, alike, judged same, meaning changed, invented, leaks, recall and earlier asked/passed), the recorded baseline, and the report (version, status, panel digest, lessons, gate, completeness, untaught mismatches, the plain and thinking panels of three modes, the rows and a refusal). **`refusal`** rules an incomplete panel, an untaught mismatch, a plain invention or leak, the cumulative meaning-change limit (2, or 5 from ten lessons), a thinking invention or leak, the median 90% recall, and the median earlier-fact retention at ten lessons. Two walks pin the refusal order with every hard target and the lesson-dependent limits and medians. Server 242/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fifty-second tranche of the synced census -- the Apple form factors)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/benchmark_form_factor.zig` | 74 | `crates/server/src/benchmark_form_factor.rs` | The coarse Apple product families for a benchmark receipt: the six families with their labels and a label lookup, the documented Apple-silicon product ids grouped by family (58 ids, converted exactly from the source), and the exact lookup that leaves an unlisted product unknown. Three walks: every label round-trips, the documented products map to their families, and the table's comptime invariant (a product maps to exactly one family, every family non-empty). Server 245/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fifty-third tranche of the synced census -- the Hy4 spellings and the DSML probe)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/hf_hy4.zig` (the table, lookup and decode), `server/tool_grammar_deepseek.zig` | 101 | `crates/server/src/hf_hy4.rs`, `crates/server/src/tool_grammar_deepseek.rs` | The Hy4-flash markers mapped to their GLM spellings (the ten-pair table, the reverse lookup ignoring the empty GLM ones, and a decode that borrows unchanged text or replaces each marker), and the DSML probe-call detection (a mark's tag head trimmed of whitespace, calls/tool_calls/function_calls opening, invoke naming the probe, parameter naming the key, the quoted attribute found with a space before its name and spaces around the `=`). Upstream's Hy4 walk passes plus a DSML walk over spaced, glued and unterminated forms. `active`/`mapped` wait on the tokenizer interface. Server 247/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fifty-fourth tranche of the synced census -- the linear-time helper)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/linear_time.zig` | 60 | `crates/server/src/linear_time.rs` | The timing helper for linear-time tests: the fastest record (nanoseconds for time limits, work to compare the two sizes), the clock (awake; the thread-CPU clock is not ported), and `fastest` running both sizes in turn each round and keeping the minimum of each. A walk pins three rounds of both sizes with the fastest kept. The thread-CPU clock (Windows cycles, a platform cpu clock) is the recorded gap, read as the awake clock. Server 248/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fifty-fifth tranche of the synced census -- the background request)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/responses_background_request.zig` | 11 | `crates/server/src/responses_background_request.rs` | A background Responses request's admission: `background` must be a JSON boolean (absent refused rather than unwrapped, the port's safe shape), `store` must be on for the response to be polled, and the POST must not stream -- each refusal the exact upstream words. A walk pins the admitted form and the three named refusals. Server 249/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fifty-sixth tranche of the synced census -- the FSR serve flags)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/cli_fsr.zig` | 15 | `crates/server/src/cli_fsr.rs` | The Metal residency flags parsed before the adapter checks support: `--ssd-experts` (a finite positive GiB size below 2^33, else refused), `--ple-on-ssd`, and `--fsr-route-trace` (a non-empty path without a NUL, else refused), any other name not theirs. The options shape upstream writes through an `anytype` is named here (`Options`), and the refusals are its `Error`. Two walks pin the fields and the named refusals. Server 251/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fifty-seventh tranche of the synced census -- the health identity and the EOS fixture)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/identity.zig`, `server/hf_eos_fixture.zig` | 45 | `crates/server/src/identity.rs`, `crates/server/src/hf_eos_fixture.rs` | The identity /health names beside the model (the release always, the engine's first backend, the picked GPU's name; empty fields left out) -- upstream's comptime introspection resolved by the caller -- and the small real tokenizer directory the HfText/HTTP EOS regressions write (a two-special-token BPE, config, tokenizer config, an optional generation document, removed on deinit). Two walks pin the identity's fields and the fixture's written files. Server 253/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fifty-eighth tranche of the synced census -- the chat deltas)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `server/chat_delta.zig` + `reply_text.zig:584` (`deltaOf`) | 12 | `crates/server/src/chat_delta.rs`, `crates/server/src/reply_text.rs` | The deltas the reply and wire endpoints share: `deltaOf` (one object with a key set to a text) and the role delta that opens a reply. A walk pins the role delta and a content one. `thinking_reserve` still waits on an engine request with `max_tokens`/`answer_max` (the port's `StreamStart` has only `think_end`), recorded. Server 254/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-fifty-ninth tranche of the synced census -- the grow-as-used KV)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/kv_grow.zig` | 46 | `crates/qwen27/src/kv_grow.rs` | Grow-as-used K/V: the growth step (a multiple of sixteen, unset or zero keeping slots full, a bad value refused), a slot's first rows, the rows for a need (rounded up by the step or a quarter more than held, capped at the context), an empty slot's admitted rows for a prompt, the per-head widening moves into a larger bf16 buffer, and a slot's K/V bytes across layers. Three walks pin the step's parsing, the row arithmetic inside the context, the head moves and the byte count. Qwen27 140/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-sixtieth tranche of the synced census -- the tap gather)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/tap_gather.zig` | 67 | `crates/qwen27/src/tap_gather.rs` | Completed shared-memory tap planes gathered on the host: at most eight planes of each kept row packed row by row as the ring stores them, the source and output sizes checked (a size overflow reading as a short buffer), the written count and kept path bounded and every row live, then each plane's bytes copied to its place. All three upstream walks pass (a 32-row noncontiguous path over five planes with its sentinel tail and the stale-row and short-output refusals; stale rows and oversized paths leaving the output untouched; eight planes at their stride with the ninth, none and short-output refusals). Qwen27 143/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-sixty-first tranche of the synced census -- the control vector's plan)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/steer.zig` (the host half) | ~45 | `crates/qwen27/src/steer.rs` | A control vector's directions on the host: the per-layer direction and the source it is built from, the plan with the strength, the layers' ids, the directions and the per-layer lookup -- with the init that refuses an empty hidden, layer total or layer list, layer 0 or one past the total, and a direction of another width. The device buffers and the steered norm's pipeline are the Metal half. Two walks pin the lookup (covered, uncovered and past the cover) and every named refusal. Qwen27 145/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-sixty-second tranche of the synced census -- the candidate layout)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/glm/dflash_candidates.zig` | 10 | `crates/glm/src/dflash_candidates.rs` | The candidate storage boundaries allocation, gather and host readback share: the device, host and read-back spans of a rank-rows block, each the same product. A walk pins the equal spans and the empty shape. This closes the last self-contained host leaf the global census scan found in a crate the workspace has (the rest sit in families with no crate yet, the qualification queue). GLM 47/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-sixty-third tranche of the synced census -- the KV page groups)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/kv_groups.zig` | 112 | `crates/core/src/kv_groups.rs` | A pool's groups sized by bytes: the four kinds, a group's bytes and its even split, the page fit of rows and of states, and the load report -- the shape with one layer's share of a page and the page bytes, and its line naming each group's row bytes, rows a page and padding (a window's ratio to a full row, a state run and a snapshot with their page counts and percentages). Three walks pin the split, the padding arithmetic and the report line. The first Linux check also caught a misplaced `#[cfg(target_os = "macos")]` from an earlier insertion (now restored to its own module), so the module runs on both platforms. Core 348/0 on macOS and 300/0 on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-sixty-fourth tranche of the synced census -- the KV pool's sizing)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/kv_pool.zig:13-187` (the sizing half) | ~175 | `crates/core/src/kv_pool.rs` | The paged KV pool's sizing over the landed groups: **`Layout`** (the stream's fixed and token bytes, page tokens, snapshot slot, run, named layers and window group) with its group, report shape, page bytes, pages, admission need and run pages; **`PerRequest`**; **`MOST_SNAPS`** and **`holdingGib`**; **`Budget`** (the room, engine share, lanes and fixed flag, cache, slots, window, paged engine, kept parts, slots-only, asked); **`Plan`** (the lanes, slots, copied bytes, pages, kept and taken); **`Error`** (no stream or too many); **`split`** (a family without slots all copies, else slots then copies); **`plan`** and **`holds`** (the room past the engine and a page a stream, the windows set aside, the cache's share made pages, and the per-stream window bound); **`holding`** with the helpers `held`, `windows` and `ownPages`. Four walks pin the layout's groups and pages, the split, a simple plan with its refusals, and the held slot count. The lease, table and pool half follows. Core 352/0 on macOS and 4/4 on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-sixty-fifth tranche of the synced census -- the retired pages' record)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/kv_pool_retire.zig:5-38` (`none`, `Credit`, `Retired`, `token`) + `kv_pool.zig:190-193` (`Lease`) | ~40 | `crates/core/src/kv_pool_retire.rs`, `crates/core/src/kv_pool.rs` | A lease's page leaving mid-stream: the retired record (last-reader tokens parallel to marked pages, the slot map, the settled token, pages pending on readers, the credits owed), its token lookup (0 when unmarked), and the lease it serves (promised pages and their ids). The credit names its lease by index where upstream holds its pointer, keeping the record self-contained. A walk pins a marked page's token, an unmarked one's zero and a credit. The pool's `retire`/`settle` and the `Pool` itself follow. Core 353/0 on macOS and the walks pass on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-sixty-sixth tranche of the synced census -- the KV pool itself)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/kv_pool.zig:190-566` (the pool half) + `core/kv_pool_retire.zig:38-158` (the functions) | ~350 | `crates/core/src/kv_pool.rs`, `crates/core/src/kv_pool_retire.rs` | The page-id owner over the landed sizing and retired record: the pool's holders and leases a page, the free stack (page 0 first), the promised count, the reclaimable/kept/leased classes, the reclaim chain, the lane ledger and notify, the nesting depth and the freed notice; its counts (total, available, reclaimable, fits, unit, census, idle, holders), ownership transitions, lease release, retain/release/drop, promise and hold with the store's reclaim, the chain's join and leave, unpromise, take, adopt, share, cover and cover_run with the table writes and rollback, trim and shrink, the run finders and claims, release_run, enter/leave and finish. The retirement functions re-enter it: retire, held/anyHeld, idle, freeOrPend, settle (pages then due credits), clear, waiting, firstDue, skip and forget, the credit holding its lease as a raw pointer under the documented contract. Walks: a promise's pages and a finish, a store hold and release, a retired page settling with its promise granted, and an aligned run. Core 357/0 on macOS and the nine walks pass on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-sixty-seventh tranche of the synced census -- the KV pages on Metal)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/metal_kv_pages.zig` (the host half) | ~200 | `crates/core/src/metal_kv_pages.rs` | The core KV pool on Metal: the 256-token page constant, the arena (pages id x page bytes, its offsets; the device buffer is the Metal half), the per-lane page tables in one shared buffer (a lane's table written through the pool's `Table` trait, its entries set and read, its byte offset), and **`Pages`** over the pool, arena, tables and leases -- init, the two buffers' byte counts, admit, cover, share, adopt (a kept prompt's pages with the rollback), trim, finish, ids and idle. The device buffers, their bindings and `initIn` are the Metal half (recorded). All seven upstream host walks pass (device null): pages reaching a table and going back, a full pool refusing a lane, growth writing only new entries with a table end refused, interleaved lanes and a run, a rolled-back window, a share, and a kept prompt's adopted pages -- plus the arena's offsets. Core 365/0 on macOS and the eight walks on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-sixty-eighth tranche of the synced census -- the paged slot's pages)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/slot_pages.zig` | 53 | `crates/qwen27/src/slot_pages.rs` | A paged slot's KV pages over its stream's life: the runner trait the helpers read (its pages, capacity, committed rows, settle and state clearing -- upstream's `anytype`), and the pool-side walks -- an opening lane promised its rows' pages, a pass growing to cover its rows (promising the rest first), a stream leaving with or without its committed rows standing, a slot starting over, and the runner-facing cover, promise, release and reset. A walk drives a test runner through a promise, a growth, a standing and a plain release (the settle seen) and a reset. Qwen27 146/0, strict all-target clippy clean (the crate is Metal-bound, so no Linux check). |

## Ported (Phase 3, five-hundred-sixty-ninth tranche of the synced census -- the ANE share policy)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/ane_policy.zig` | 39 | `crates/qwen27/src/ane_policy.rs` | The fp16 Neural Engine prompt share's policy: the off default, the not-qualified-exact note, the 32 MiB private-overhead price, the column count parsed from an override (a non-digit refused, an overflow or negative one as Zig reads it), and whether the share is asked for (a count on a tensor-unit chip). All four upstream walks pass (the default and opt-in, the chip gate, the malformed and overflowing overrides, the overhead). Qwen27 150/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-seventieth tranche of the synced census -- the myelin dispatch hook)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen27/myelin_open.zig` | 32 | `crates/qwen27/src/myelin_open.rs` | The Open-Kernel dispatch hook: the **`Dispatch`** record (a pipeline and its declarative launch geometry) with the default constructor and **`tg`** (the override, each dimension at least one, or the default), the **`Hook`** trait (upstream's function pointer and ctx), and **`resolve`** (the base pipeline with defaults, or the hook's dispatch). A GPU-gated walk pins the default geometry, the clamped override and the hook's decision. Qwen27 151/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-seventy-first tranche of the synced census -- the prompt input)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/glm/prompt_input.zig` | 8 | `crates/glm/src/prompt_input.rs` | A prompt chunk staged on the shared input buffer: the range checked first (an empty or out-of-range chunk refused), the pending decode windows settled and the io flushed, then the rows staged with one MTP lookahead row except after the prompt's last. The io is the `Input` trait (upstream's `anytype`), and the refusals are `Error`. A walk records the settle/flush/stage order, the lookahead and its absence at the end, the three range refusals and a flush failure before any staging. GLM 48/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-seventy-second tranche of the synced census -- the LoRA zero skip)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/lora_zero_skip.zig` | 11 | `crates/nemotron/src/lora_zero_skip.rs` | The opt-in output kernel that skips zero xa ranks: the dense and sparse kernel names, the switch's name, the boolean read factored into a testable `parse` (exactly 0 or 1, unset off, anything else refused) and `on` reading it from the environment. A walk pins every accepted and refused value and the two kernel names. Nemotron 70/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-seventy-third tranche of the synced census -- the plan's options)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cli/plan_options.zig` | 32 | `crates/cli/src/plan_options.rs` | The memory-affecting Metal plan flags with serve's defaults: the start options (context, eight lanes, whether the count is fixed or named, the prompt-cache GiB) and their one-flag parse -- a non-negative context, `auto` (eight lanes, not fixed) or a counted one (one to 128, fixed; a refused value still marks the count named, as upstream), a finite non-negative prompt cache below 2^34 GiB, an unknown flag not theirs. Two walks pin the defaults and every flag's acceptance and refusal. Tensorfold-native 28/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-seventy-fourth tranche of the synced census -- the TFQ3 output preflight)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cli/tfq3_cli_output.zig` | 70 | `crates/cli/src/tfq3_cli_output.rs` | Source/output alias and existing-output preflight for TFQ3 conversion: the canonical source and output paths (an existing path resolved directly, a missing basename through its real parent), an overlap of either inside the other refused before conversion, and an output that is absent (fine), empty (fine) or non-empty (refused unless allowed). The error writer is the caller's. Two walks pin the preflight's outcomes with their messages, the overlap edges, the canonicalization of a missing basename and whole-component containment. Tensorfold-native 30/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-seventy-fifth tranche of the synced census -- the pull progress)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cli/pull_progress.zig` | 71 | `crates/cli/src/pull_progress.rs` | Byte-only pull progress, no repository, cache path or credential reaching the writer: the status (its writer, terminal flag and shown flag) and its update -- a twenty-cell bar, the percent over a u128 product (a nearly complete maximum-size transfer stays below 100), the GiB done and total, the rate in MiB/s and the ETA (or `--`), one line on a terminal (carriage return and erase) and a newline otherwise -- and its finish. Both upstream walks pass (the ETA and one terminal line, the maximum-size percent, the empty total at 100). Tensorfold-native 32/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-seventy-sixth tranche of the synced census -- the directional slope)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cli/qwen35_slope.zig` | 90 | `crates/cli/src/qwen35_slope.rs` | The directional-check diagnostics: a least-squares **`Fit`** (the running sums and their slope), **`richardson`** (the cubic term removed from two step slopes, reported apart from the acceptance test), and the **`Residual`** of a bf16 perturbation row -- the bit pattern read as the high half of an f32, non-finite refused, magnitudes sorted, the largest `ceil(width/100)` trimmed for the RMS, with the reported norm and accepted step. Both upstream walks pass (a cubic's 25 h squared bias removed by Richardson; a sink changing the norm but not the trimmed step, with a NaN and an all-zero row refused). Tensorfold-native 34/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-seventy-seventh tranche of the synced census -- the request starts)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/cuda_request_starts.zig` | 11 | `crates/qwen35/src/cuda_request_starts.rs` | The message-start resume decision: the switch's name, the default off, and the read -- exactly "1" on, unset the default, anything else off -- over the now-ported profile registry. A walk pins every value, that the switch is registered, and leaves the live read unasserted. Qwen35 43/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-seventy-eighth tranche of the synced census -- the environment rule record)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `platform/environment.zig:7-60` (the record) + `platform/environment_words.zig` | ~110 | `crates/core/src/environment.rs`, `crates/core/src/environment_words.rs` | The environment registry's base: the one refusal, the fifteen scopes, the twenty-three read kinds, the **`Rule`** record with every field and its default (the alias retirement release), its scope match, and whether a kind is a real; then the word shapes a row checks -- **`equal`** under the row's case rules, **`word_set`** (a bit a word, the all-ones switch, the exact entry count), **`name_count`** (a comma list's nonblank entries, control characters refused, one to max) and **`pair_count`** (each entry one colon between nonblank sides). The rule tables and the parse/check/read logic follow on this branch. Four walks pin the word set, the name and pair lists. Core 368/0 on macOS and the four walks on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-seventy-ninth tranche of the synced census -- the environment rule tables)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `platform/environment.zig`'s stock rules + `environment_safe_rules.zig`, `environment_dsv41_rules.zig`, `environment_inkling2_rules.zig` | ~260 | `crates/core/src/environment_rules.rs` | The reviewed rule tables converted exactly from the source texts: the stock rows, the safe ones, the DeepSeek-V4.1 ones and Inkling 2 Mini's twenty-two (as a slice where upstream returns a fixed array). Each row's fields map to the ported `Rule` (the aliases' retirement release, the optional scopes and flags), 425 rows in all. A walk pins every name unique and every row carrying its help text. The parse/check/read logic follows. Core 369/0 on macOS and the environment walks on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-eightieth tranche of the synced census -- the environment parse and readers)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `platform/environment.zig:305-472` (the lookup and readers) | ~140 | `crates/core/src/environment.rs`, `crates/core/src/environment_read.rs` | The registry's reading: **`rules`** (the four tables in order), **`retired`** (a dotted version at or past a row's retirement), **`rule`** (the row, a panic when unregistered), and the readers -- **`parse`** (unset or a preserved blank as none; the row's trim, first-digit rule, word/word-set/pair, `auto` as zero for parallel, toggle words, name/pair lists, a path as zero, a real as its bits, a range as lo above hi, flag/bit-width, then the whole number against every kind's ceiling and the row's min/max/step/only/multiple, the positive and MiB rules, the prompt shape and the ROCe GID bound), **`toggle`**, **`real`**, **`describe`** (a path's text never shown), **`checked`**, **`check`**, the **`Plain`** decode with **`value`** and **`read`**, **`range`**, **`pair`**, **`path`**, **`list`**, **`checkScope`** over an injectable environment (aliases masked by their canonical name), **`masked`**, **`device`** and **`parallel`** (the flag winning). Five walks read each kind over the real table (flags, words, parallel, reals, paths), pin the retirement, the path-hiding description and a scope check, upstream's parse walks included. Core 373/0 on macOS and the nine environment walks on the Ubuntu box, strict all-target clippy clean. `environment_flags` and the startup `refusal` follow. |

## Ported (Phase 3, five-hundred-eighty-first tranche of the synced census -- the environment flags and startup refusal)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `platform/environment_flags.zig` + `platform/environment.zig:514-534` (`refusal`) | ~55 | `crates/core/src/environment_flags.rs`, `crates/core/src/environment_read.rs` | The switches a startup checks (each backend or feature on, the device and segment overrides, the carveout and parallel-named flags) with their scope inclusion and rule inclusion, and the startup **`refusal`**: the first malformed value among the checked scopes, described, with the carveout's sub-rows only under a carveout, the daemon's socket/key rows only when lending, the DRM card only under a carveout from drm, a device flag silencing the device row, a named parallel silencing its row, a trees-off switch masking the draft rows, and an alias masked by its canonical name. A flags walk pins the scope inclusion; a refusal walk pins the checked-scope gating, the carveout, the device flag, the trees switch and the alias masking. Core 375/0 on macOS and the eleven environment walks on the Ubuntu box, strict all-target clippy clean. The valid-cases table follows.

## Ported (Phase 3, five-hundred-eighty-second tranche of the synced census -- the environment valid cases)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `platform/environment_valid_cases.zig`, `environment_inkling2_valid.zig` | ~600 | `crates/core/src/environment_valid_cases.rs` | The valid forms of each environment setting and the number each reads as, converted exactly from the source texts: 570 cases (the stock, safe, DeepSeek and Inkling 2 tables together) with the shared-default rows by backend and Apple GPU generation. A walk parses **every one of the 570** through the ported `parse` and checks its number -- upstream's own environment_test check -- which also drove three real fixes in the parse: Zig's base-0 auto-detected radix now mirrored, the DeepSeek rules converted in, and the case table's `\r` escape decoded correctly. Core 376/0 on macOS and the twelve environment walks on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-eighty-third tranche of the synced census -- the Flash Next startup check)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/env_validate.zig` | 13 | `crates/flashnext/src/env_validate.rs` | The startup check over the completed environment registry: every Flash Next-scoped row parsed as its later reader parses it, with the registry's injectable scope check, and the loader's own `BadLoadThreads` kept for a malformed `TF_FLASHNEXT_LOAD_THREADS` in the process environment. `Error` is the two refusals. A walk pins an unset table, a valid thread count and a malformed setting's plain refusal (the thread-count error needs the process environment, as upstream's fallback reads it). Flashnext 196/0, strict all-target clippy clean (the crate is Metal-bound, so no Linux check).

## Ported (Phase 3, five-hundred-eighty-fourth tranche of the synced census -- the MLA pool prefix move)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/glm/pool_move.zig` | 18 | `crates/glm/src/pool_move.rs` | The shared MLA prefixes moved after GPU completion: the geometry named (KV latent, index width, pool rows) and a block's four views, with the move of `at` rows from one pool region to another at each buffer's stride (the pool's rows a kpool and one more), the overlapping case in memmove order -- Rust's `copy_within` where the Zig picks forwards or backwards by the addresses. A walk pins each stride's destination and an overlapping move that keeps its source. GLM 49/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-eighty-fifth tranche of the synced census -- Gemma 4's geometry)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/gemma4/config.zig:4-63, 111-113` (the constants, the geometry record, the three models) | ~60 | `crates/gemma4/src/config.rs` (a new crate) | Gemma 4's admission begins: the shared vocabulary, the sliding and global head dims, the window, the eps and softcap, the two rope thetas and the global rotated pairs; the per-sixth-layer global rule; the **`Geometry`** record (hidden, layers, intermediate, query and KV heads, the E-series' per-layer input and shared layers, keys-as-values) with its unified check, cache owners, per-layer KV heads and widest q/kv widths; and the 31B, 12B and E4B geometries, with the per-layer array bound as a walk. A second walk pins the derivations. Gemma4 2/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. The quantization table (`widths.zig`) and the config parse follow.

## Ported (Phase 3, five-hundred-eighty-sixth tranche of the synced census -- Gemma 4's widths)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/gemma4/widths.zig` | 223 | `crates/gemma4/src/widths.rs` | Gemma 4's MLX affine width a module, read once from the config's quantization table: the kernel-readable bits and group, the fast width, the layer's seven linears in order, the per-module table (the layers, embedding, vision, the E-series' per-layer inputs and table, each defaulted to fast), the fast-only check, and the read -- unquantized modules refused unless they are E-series per-layer inputs, the table detected through the MLX width reader, each layer's modules named (a global layer's v_proj skipped unless the model has global values), and every width checked readable by name. All five upstream walks pass (a uniform table, per-module spellings, the nine refused widths, the global v_proj, and the per-layer inputs). Gemma4 7/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, five-hundred-eighty-seventh tranche of the synced census -- Gemma 4's config parse)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/gemma4/config.zig:72-263` (the refusals, the config, the helpers and the parse) | ~190 | `crates/gemma4/src/config.rs` | The config's refusal set (joined to the widths' and a JSON parse), the admitted **`Config`** (geometry, widths, context, up to four end ids) with `read` and the dense-backend `requireDense` refusing each E-series need by name, and the host rules: the cache owner (the last layer of its kind before the shared tail), the head dim by layer kind, and the proportional RoPE inverse-frequency table (zero past the rotated pairs). **`parse`** admits the two model types (the unified text tower named), detects the E-series, checks the MoE refusal, the E-series keys against each other, the K-equals-V flag, the wide MLP and bias, the activation, tying, every pinned dimension, the per-layer input and shared counts, the global heads (a JSON null skipped as upstream does), eps and softcap, the layer-type pattern, both rope blocks, the quantization table (a second spelling must agree), the context, and the end ids. Six walks over the real fixtures: the 31B, 12B-unified and E4B configs admitted (the last refused by name for each dense need), the cache owners, the cache-layer counts and the head dims with the RoPE table. The fixture-editing boundary walks follow. Gemma4 13/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too.

## Ported (Phase 3, five-hundred-eighty-eighth tranche of the synced census -- Gemma 4's config boundaries)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/gemma4/config.zig:271-326` (the fixture helper and the context and EOS boundary walks) | ~40 | `crates/gemma4/src/config.rs` (tests) | The fixture-editing helper (a key set at the root or in the text tower, the root's end ids removed first) and two upstream walks over both the 31B and 12B fixtures: the context refused for every out-of-range value before any unsigned conversion (the i64 minimum and maximum included) and admitted at 1 and 262,144 with the exact value kept; the end ids refused as a scalar or an array at the root and the text fallback (negative, past the vocabulary, past u32, a four-id array with a bad last, empty, null, a string) and admitted at 0, 262,143 and their pair, every kept id below the vocabulary. Gemma4 15/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, five-hundred-eighty-ninth tranche of the synced census -- Gemma 4's config layouts)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/gemma4/config.zig:391-514` (the remaining config walks) | ~80 | `crates/gemma4/src/config.rs` (tests) | The rest of upstream's config suite, mirrored: thirteen malformed E-series edits (a shared count at or past the layers, negative, one too many, a missing owner; zero per-layer input sizes; other hidden/vocab widths; K-equals-V flipped; a non-null global head count; another window; another layer count), the model type carrying the other geometry's sizes (a dense 12B, a unified 31B, sixty layers, wider KV), five unified-layout refusals (the text model type, per-layer inputs, shared layers, MoE, bits), six Gemma-4 ones (MoE, the unified type, K-equals-V, shared layers, per-layer inputs, the window), the per-module widths with quantization_config required to agree, and the E4B's global v_proj entry read. The widths' error set is flattened into the config's, as upstream's union is (a walk caught the nesting). Gemma4 21/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, five-hundred-ninetieth tranche of the synced census -- the fused lane's layout)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/gemma4/fused_lane.zig:15-32` (the layout's host side) | ~18 | `crates/gemma4/src/fused_lane.rs` | The fused lane extension's launch shape over the shared lane layout: the record with its defaults, the threadgroups a dispatch's group holds, the threadgroup memory it takes (softmax partials, the inputs, the tables), and the validation -- the lane's own shape first, then the fused ones (the reg layout required, the thread count a group multiple within 1,024, whole tiles a group, at most 16 x rows, no ranges) and the 32 KiB limit. **`Error`** joins the lane's to the two fused refusals. The device availability, source text and compiled projection are the Metal half. Two walks pin a whole-group layout's bytes and validation, and the ragged, off-group and oversized refusals. Gemma4 23/0, strict all-target clippy clean; the module is gated with the macOS-only lane projection it reads, so the Ubuntu check covers the rest of the crate. |

## Ported (Phase 3, five-hundred-ninety-first tranche of the synced census -- the purgeable weight states)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `metal/purgeable.zig` | 21 | `crates/metal/src/purgeable.rs` | MTLPurgeableState's ABI values (keep current, non-volatile, volatile, empty) and the two transitions an idle weight release asks for: the release (volatile: the OS may discard the contents while no GPU work reads them) and the restore (non-volatile), with the read of a previous state as discarded when it is empty. Upstream's walk passes (the two transitions and the discarded read over every state). Metal is macOS-only, so no Linux check applies. Metal 21/0, strict all-target clippy clean. |

## Ported (Phase 3, five-hundred-ninety-second tranche of the synced census -- Hy4-flash's index groups)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/hy4_flash/index_groups.zig` | 61 | `crates/hy4flash/src/index_groups.rs` (a new crate) | Logical sparse-index groups shared by CUDA and Metal, token slots defining the boundaries: the slot constant, the pool shape, an append (the first whole group, how many closed, the pending slots -- each completed group consumes four slots and takes the first's rotary position), and the frontier the sparse selector ranks with (the visible end, the closed groups, the current group's start, and the groups to recall under the budget, the query group excluded). **`Error`** is the overflow or a zero budget. Both upstream walks pass plus the two refusals. Hy4flash 2/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, five-hundred-ninety-third tranche of the synced census -- Hy4-flash's draft inputs and routed rows)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/hy4_flash/route_window.zig`, `dfly2_inputs.zig` | 80 | `crates/hy4flash/src/route_window.rs`, `crates/hy4flash/src/dfly2_inputs.rs` | The routed rows a Metal block takes (the decode window, the prompt chunk and whether a scratch of some rows serves; the source-grep half of upstream's walk is not ported) and the DFly2 draft inputs: the prepared frame, `prepare` (the target row surviving rejection, the anchor one past it, the block masked with its first token the bonus one and its positions consecutive, refused for a ragged or short block or a bad rejection count, none for no bonus or no room), and `reuse_indices` (target sparse indices below the local window's start, then the local prefix, then each query's causal draft prefix, every slot preset to -1). All three upstream walks pass plus the refusals. Hy4flash 5/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, five-hundred-ninety-fourth tranche of the synced census -- Inkling 2's prefill policy)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/inkling2/prefill_warm.zig` | 26 | `crates/inkling2/src/prefill_warm.rs` (a new crate) | The prefill tail-window tap gating and full-prompt DFlash2 warm absorb: the tail start (the prompt less the window and block, saturating), whether a chunk ending there overlaps the active window and needs taps, the rows a drafter absorbs from a start (up to the last prompt row when warming it), and whether the final row was reached. Two walks pin the saturating tail, the chunk overlap, the row limit with and without the warm, and the reached check. Inkling2 2/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, five-hundred-ninety-fifth tranche of the synced census -- DeepSeek-V4.1's metadata and target masks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/deepseek_v41/checkpoint_metadata.zig`, `target_masks.zig` | 41 | `crates/deepseekv41/src/{checkpoint_metadata,target_masks}.rs` (a new crate) | The EXL3 metadata dialect admission (a non-object block refused, a missing named field, legacy 1.x admitted as is, dsq-1 with a parenthesized producer annotation and its inst3/mcg/mul1 codebook under an always output scale, every other dialect refused by name) and the grammar masks remapped to the resolver's selected chain rows (a zero tree or a ragged table refused, an empty table no work). Walks pin the dialect table and the row selection. Deepseekv41 2/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, five-hundred-ninety-sixth tranche of the synced census -- Gemma 4's image geometry)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/gemma4/image.zig:4-53` (the geometry and budget half) | ~50 | `crates/gemma4/src/image.rs` | The image processor's host side: the patch and pooling constants, the accepted soft-token budgets and the checkpoint's cap, the special ids, the merged patch width and the two layouts, the prepared-image fields, the aspect-preserving target size (the largest 48-multiple sides fitting the patch budget, one side kept at 48 with the other's whole ratio capped, too small or too large refused) and the largest budget within a share. Both upstream walks pass (the five fixture grids and the single-side cases; the budget table). The `For(picture)` preparation waits on the picture decoder. Gemma4 25/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, five-hundred-ninety-seventh tranche of the synced census -- DeepSeek-V4.1's greedy pick)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/deepseek_v41/greedy.zig` | 69 | `crates/deepseekv41/src/greedy.rs` | Greedy's host step: the row's largest logit by a strict `x > best`, so a tie keeps the lowest column, a NaN first row is column 0 and a later NaN never wins -- the same pick as upstream's vector pass, which the port documents as its optimization. A walk compares the pick against the contract's own scalar loop over empty, single, tied, negative, NaN-leading, NaN-inside and all-minus-infinity rows, and pins the tie rule. Deepseekv41 3/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, five-hundred-ninety-eighth tranche of the synced census -- DeepSeek-V4.1's numeric text)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/deepseek_v41/config_number.zig` | 62 | `crates/deepseekv41/src/config_number.rs` | The config's numeric text read as Python's int would: a JSON number (its text rendered, since serde_json keeps no spelling) or a string, the whole text first tried as a plain integer of the type, else its sign, exponent and dot walked -- digits counted, a nonzero discarded fraction refused, a negative nonzero value an unsigned overflow, zeros kept, the kept digits accumulated with overflow checks, and the exponent's shift applied at most twenty times -- so `1.5e3` is 1500, `2.0` is 2 and `1e30` overflows a u32. A walk pins every shape over u32 and the u64 maximum. Deepseekv41 4/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, five-hundred-ninety-ninth tranche of the synced census -- Inkling 2's 8-bit pack)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/inkling2/q8_pack.zig` | 129 | `crates/inkling2/src/q8_pack.rs` | Host-side MLX affine 8-bit quantization and NAX reg_layout tile packing for the DFlash2 drafter: the BF16 helpers and Metal-matching half-to-even rounding, a `[n, k]` group-of-64 quantization (min/max, the signed scale from the larger-magnitude edge, the bias when the edge's code is nonzero, BF16-rounded metadata, and four low-byte-first codes a word), the in-place tile-to-reg permutation with its shape refusal, and the two tile packers writing reg-ordered words and metadata with the padded live rows. Walks pin the rounding, a group dequantizing within a step, and the permutation's refusal and bijection. Inkling2 5/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, six-hundredth tranche of the synced census -- DeepSeek-V4.1's Engram discovery)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/deepseek_v41/engram_discovery.zig` | 88 | `crates/deepseekv41/src/engram_discovery.rs` | Index-only Engram shard discovery, no config, payload, device or network opened: the safe repo-relative path rule (no root, backslash, control or colon, no empty/dot/dot-dot component), and `list` -- the weight map's Engram weight and scale entries, their paths checked, a bare name resolved under an explicit prefix (never an already nested path), duplicates dropped and the result sorted, with a bad prefix, malformed index, bad path or no Engram tensors refused by name. `run` writes each path a line from the index file, a missing one naming the download first. Upstream's walk passes whole (the flat and prefixed lists, all five refusals, and the file run). Deepseekv41 5/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, six-hundred-first tranche of the synced census -- DeepSeek-V4.1's lockstep)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/deepseek_v41/lockstep.zig` | 108 | `crates/deepseekv41/src/lockstep.rs` | A session operation every rank runs in the leader's order then agrees: the fatal error names (transport, device, memory), the `is_fatal` check, the `Agree` callback (each rank's verdict AND-ed, upstream's function pointer and ctx as a trait), and `agreed` -- a soft rank failure votes not-done and the request goes on, a pass votes done, and a fatal error comes back as it is with no vote. **`AgreedError`** keeps the fatal error or the agreement's own failure. A walk pins the fatal names, the no-vote fatal path, the soft failure agreed false and a pass agreed false when another rank failed. Deepseekv41 7/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, six-hundred-second tranche of the synced census -- DeepSeek-V4.1's serve line)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/deepseek_v41/serve_line.zig` | 116 | `crates/deepseekv41/src/serve_line.rs` | The startup settings each rank reports after its model loads: the source of a setting (default or set), the transport, a resolved value, and the settings a repeated-prompt A/B compares -- resolved from the engine's state with only the provenance from the environment (the getter as a closure), the line naming each value with its source, and the print that adds the ignored-TF_ROCE notice. All three upstream walks pass (the source mapping and identical rank lines, TF_ROCE alone never marking the transport, the notice printed once). Deepseekv41 10/0, strict all-target clippy clean, and the walks pass on the Ubuntu box too. |

## Ported (Phase 3, six-hundred-third tranche of the synced census -- the EXLR8 release sidecars)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_release.zig` | 73 | `crates/core/src/exlr8_release.rs` | The published EXLR8 SHA256 and size sidecars: the sidecar path of a release file (experts, dense, manifests and index slices nested, a flat `exlr8-*.safetensors` at its stem; a `..` or absolute path refused), the parsed sidecar (64 hex digits and a decimal size, whitespace apart, anything else refused), and the whole-file check (the size compared first, an empty file against the empty digest, else the mapped file hashed and compared). Upstream's walk passes plus a file walk (a good sidecar, a wrong size and digest as false, the empty file, a missing sidecar as an error). Core 378/0 on macOS and the walks pass on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-fourth tranche of the synced census -- the EXLR8 kernel arguments)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_job.zig` | 139 | `crates/core/src/exlr8_job.rs` | The EXLR8 projection kernels' arguments, one layout for Metal and CUDA: the row maximum, the no-entry word, the row capacities and the split-kernel table with the capacity, set-count and split choices; the ABI records (`Job`, `Rows`, `Rotate`, `Combine`, `DenseJob`) with the Zig field defaults kept (the no-entry words, manual defaults) and the dense int4 format number; and `denseGroups` (a job's 32-row blocks in order). Upstream's walk passes: every record's byte size matches the kernels (48/16/48/32, the dense job 64) and every capacity, set and split value. Core 379/0 on macOS and the walk passes on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-fifth tranche of the synced census -- the EXLR8 tile codec)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_codec.zig` | 254 | `crates/core/src/exlr8_codec.rs` | The EXLR8 tile codec: the tile's byte width, the OCP E4M3 conversions (nearest even, saturating, the subnormal steps, NaN by sign) and the E8M0 scaling, the mcg codebook's per-state code (through the ported EXL3 codebook and half decoding), the word-based 16-bit tile state, the value placement, a tile's decoded codes, the run order and decode, the f64 fast Walsh-Hadamard reconstruction W = diag(suh) Hb T Hb diag(svh), the fp32 reference reconstruction (its Hadamard entry, ordered fused chains), and the per-block |T| sums. Upstream's three walks pass (E4M3 round-trips and pins, the word state against the scalar EXL3 bitstream at K2/K3/K4, a sign-only block's transform), plus the placement's bijection and a run decode. Core 383/0 on macOS and the eight walks on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-sixth tranche of the synced census -- the EXLR8 codebooks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_codebooks.zig` | 124 | `crates/core/src/exlr8_codebooks.rs` | The eight trellis codebooks and their widths: a name parse and the pair/fp16/state bits, the integer hash (a pair book splitting two hashes by parity), the raw fp16 value (the mul1 books scaled and biased, the mcg books summed from two hashed halves), and the kernel value (the fp16 books' integer times the scale, else E4M3-quantized or kept); then the trellis width from a `kN[p5]` name with its bounds, the tile bytes, the kernel tag (a plain mcg book's half count or a marked word), the circular 16/20-bit state, and the tile decode at its placements. A walk pins the name round-trips and bit reads, the trellis widths and tags, and a zero tile's state and decoded values. Core 386/0 on macOS and the walks on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-seventh tranche of the synced census -- the EXLR8 metadata)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_metadata.zig` | 212 | `crates/core/src/exlr8_metadata.rs` (+ the safetensors `Header` and `parseHeader`) | The EXLR8 file's metadata: the JSON helpers (a string, object, array by key, a width in halves), the stored **`Store`** (a trellis width or `mxfp4`/`fp8b32`, named and sized a unit), the **`Geometry`** (hidden, intermediate, experts, layers, first MoE, shared width) parsed with GLM's defaults and every dimension checked, its units, block rows and round-robin owner, the **`View`** (the whole file's header, metadata and geometry, its tensors by name with dtype and shape checks, a metadata document, and a tensor's trellis or expert codebook selection), and the **`Selection`** (an expert's trellis by the table) with the codebook definitions checked against their hashes and a table's declaration. The safetensors crate gains `Header` and `parseHeader`. Four walks pin the stores, the geometry and its owner, a whole file's view over a hand-built image (with an unsupported format refused), and the codebook definitions and selection. Core 390/0 on macOS and the walks on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-eighth tranche of the synced census -- the EXLR8 native unit)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_native.zig` | 46 | `crates/core/src/exlr8_native.rs` | A native expert unit keeping the source FP4/FP8 bytes (no trellis rotation or side vector): the store, hidden width, down flag, bytes and checksum, with the checksum verify, the rows and columns by direction, and the decode -- mxfp4 codes at their block scales or E4M3 values at theirs, a trellis store, a byte count that is not the unit's or a wrong output length refused by name. A walk pins the verify, the direction's shape, a zero decode, the three refusals and an fp8 decode. Core 391/0 on macOS and the walk on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-ninth tranche of the synced census -- the EXLR8 fixture)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_fixture.zig` | 31 | `crates/core/src/exlr8_fixture.rs` | The specification-built in-memory containers the reader and corruption-control walks use: an image over a metadata document and named tensors (each with its dtype, shape and bytes, the offsets laid end to end) parsed as a metadata view, and the 64-byte `i64[8]` record. The image is leaked so the view may borrow it, as upstream's arena owns it for the test's life. A walk pins the view's tensor reads and the record's words. Core 392/0 on macOS and the walk on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-tenth tranche of the synced census -- the EXL8 dense cluster and profiles)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_{dense,dense_files,dense_decode,descriptions,profiles,qheal,profile_file}.zig` (+ metadata `resolve`) | ~880 | `crates/core/src/exlr8_{dense,dense_files,dense_decode,descriptions,profiles,qheal,profile_file}.rs` | The written half of the EXL8 core: the matrix record and its per-format shape checks, row reads, trellis codes and block verification; the strict v4 descriptions reconciled with the legacy words; the split matrix; the reference decode with its two ordered Hadamard products; the manifest document with its selection and requirements; the qheal overlay, address grammar and eligibility; and the unambiguous profile file. The experts cluster and qheal's half remain. Core 398/0 on macOS and the twenty-three EXLR8 walks on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-eleventh tranche of the synced census -- the EXL8 experts halves and layer)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_experts.zig` (131), `core/exlr8_layer.zig` (263, the host side) | ~390 | `crates/core/src/exlr8_experts.rs`, `crates/core/src/exlr8_layer.rs` | The MoE layer's index and halves: the layer constants and projection, a half's shape, order, width spec, checksum verification and `suh`/`svh` scale vectors (a down half's channels in, the hidden side out), the width entry and path, the metadata strings; and the layer over its index and width views -- the store slot mapping, the stored check, the geometry inferred from the index, the signs and width lists, the opening of the index and each requested width with its selections, over leaked views (the port's arena stand-in). 26 EXLR8 walks pass, core 401/0 on macOS and the same walks on the Ubuntu box, strict all-target clippy clean. `unit_decode`, `slices` and qheal's `half` remain. |

## Ported (Phase 3, six-hundred-twelfth tranche of the synced census -- the EXL8 unit decode)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_unit_decode.zig` | 35 | `crates/core/src/exlr8_unit_decode.rs` | One verified expert unit materialized in HF orientation with the same ordered FP32 reference transforms: a native unit through its own decode, or a trellis half's tiles decoded at their projection offsets (the down projection's own), then the two ordered Hadamard products with both scale vectors. A failed checksum, a wrong output length or a bad tile is refused by name, and `Half` is Clone for the walks. Its walk decodes a small zero half, refuses a wrong checksum and a short output. Core 402/0 on macOS and the walk on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-thirteenth tranche of the synced census -- the EXL8 slices' identity and qheal's half)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_slices.zig` (first part), `core/exlr8_qheal.zig:60-79` (`half`) | ~150 | `crates/core/src/exlr8_slices.rs`, `crates/core/src/exlr8_qheal.rs` | A rank's packed index slice: the format, store, TP ranks and unit size checked with the set identity, one layer's packed tensors and codebook table read, and the expert/unit identity with the owner check. qheal's half heals one unit's channel and block vectors after the stored bytes' checksum, the shared expert folded. A slice walk admits one rank, reads its layer identity and refuses a wrong set or rank. Core 403/0 on macOS and 28 EXLR8 walks on the Ubuntu box, strict clippy clean. The slice's unit reads, base verification and manifest bundles remain. |

## Ported (Phase 3, six-hundred-fourteenth tranche of the synced census -- the EXL8 slice unit reads)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_slices.zig:123-193` (`unit`, `readUnit`, `healedUnit`, `verifyBase`) | ~70 | `crates/core/src/exlr8_slices.rs` | A packed unit read at its offset: the tensor bounds checked, the trellis book matched against the selected one (and the ids where a table selects them), the half's channel, block and signs taken from the slice, the base index's offset, length, checksum, channel and block verified against it (its own checksum too), and the heal through the overlay with its `slices.tpX....chan`/`block` overrides. Core 403/0 on macOS and 28 EXLR8 walks on the Ubuntu box, strict clippy clean. `bundled` (the pre-healed manifest slice) remains.

## Ported (Phase 3, six-hundred-fifteenth tranche of the synced census -- the EXL8 core whole)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_slices.zig:216-233` (`bundled`) | ~17 | `crates/core/src/exlr8_slices.rs` | The manifest's pre-healed slice for one rank: its `slices` metadata entry as the view's metadata (the format forced to the v4 index slice), the geometry re-parsed, the prefixed names taken, the slice admitted and marked pre-healed, and its identity checked against the rank and store asked. A missing entry is no bundle. The walk covers it over the slice fixture. |
| -- | -- | -- | **With this the EXL8 core is whole**: every `core/exlr8*.zig` module the component needs is ported (`release`, `job`, `codec`, `codebooks`, `metadata`, `native`, `dense`, `descriptions`, `dense_files`, `dense_decode`, `profiles`, `qheal`, `profile_file`, `fixture`, `experts`, `layer`, `unit_decode`, `slices`). Core 403/0 on macOS and 28 EXLR8 walks on the Ubuntu box, strict all-target clippy clean. |


## Ported (Phase 3, six-hundred-sixteenth tranche of the synced census -- the EXLR8 pack)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_pack.zig` | 266 | `crates/core/src/exlr8_pack.rs` | The GPU operands of one node: the pack's 64-byte-aligned byte arena, fp16 halves, signs, tile-run bases, dense jobs and trellis jobs, with a matrix's linear slice (its checksum first, the alignment checked, a trellis or row-stored path), the row-stored job per format (int4/int8/fp8 sharded by input or not, row trellis with its tag and the joined scales, mxfp8 with its exponent flag, fp8 block and row, bf16/fp32), the trellis job (the tag and tile bytes, the input side's shared rotation or suh, svh, and per-output jobs with their bases for either side), the native unit's dense job, an expert half's tiles and side data, a layer's signs, and a plain vector. Upstream's walk passes (a row-stored fp8 slice's job covers its outputs and keeps its rows, and a misaligned slice refuses). Core 406/0 on macOS and the walk on the Ubuntu box, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-seventeenth tranche of the synced census -- the EXL8 host chain)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/exlr8_{manifest,pack}.zig`, `core/exlr8_layer.zig:126-193` (`entry`, `storeEntry`, `unit`, `half`, `selected`), `families/qwen4/exlr8_{experts,pack}.zig` | ~780 | `crates/core/src/exlr8_{manifest,pack}.rs`, `crates/core/src/exlr8_layer.rs`, `crates/qwen4/src/exlr8_{experts,pack}.rs` | The host side of the EXL8 device chain, merged from the `qwen4-exlr8b` branch: the manifest's per-layer expert widths; the pack's GPU operands (linear slices, row-stored and trellis jobs, native units, halves, signs, vectors); the core layer's entry, store entry, unit, half and manifest-selected heal; and qwen4's expert source (profile selection, packed and digest checks, the manifest validation, the selection identity, the checked unit, the layer open, the source open) with its pack (descriptors, layer templates and the pure jobs builder). Every walk passes: core 406/0 on macOS and the EXLR8 walks on the Ubuntu box, qwen4 130/0, strict all-target clippy clean. The device links (exlr8_runtime, metal_experts, metal_exlr8, limits_sources) remain. |

## Fixed (Phase 3, the crate's documentation links)

`cargo doc --no-deps -p tensorfold-core` is now warning-free. Its forty-odd unresolved intra-doc links were prose brackets (`[i]`, `[n]`, `[taps]`, ...) rustdoc read as links, and two literal `<n>` chip names it read as HTML; each is now escaped or in backticks, doc comments only. The block crate's future-incompatibility note is the one remaining line, third-party. Core 406/0, strict all-target clippy clean, doc tests passing.

## Ported (Phase 3, six-hundred-nineteenth tranche of the synced census -- the EXL8 runtime forward and the Metal EXL8 host records)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/exlr8_runtime.zig:64-90` (`forward`) | ~35 | `crates/qwen4/src/exlr8_runtime.rs` | The bounded schedule whole: the layer/row gate (a layer past the loaded ones, zero rows, or more than 128 refused), the `W`-row window loop, each window's sub-row views, then `route`, `jobs`, the input rotate, the gate/up projection, `swiglu`, the slot rotate with its scale table, the down projection, `combine` and `mix` with upstream's exact arguments, signs and geometries. `Kernels` gained `swiglu` (upstream's `g.swiglu`); the scratch table is a `Vec` so the kernels see the real buffers (ADR-040), and a failed load releases every completed buffer. Walked over the fake kernels: both windows' full argument sets, the shape gate, an arena refusal and a planted kernel failure. Qwen4 141/0, strict clippy clean. |
| `families/qwen4/metal_experts.zig` (the records and `checked`) | ~12 | `crates/qwen4/src/metal_experts.rs` | `Route` and `Mix`, the constant-buffer records `moe_route.metal` reads, and `checked` (a routed tensor's shape then its allocated element count over a `BufferLen`). A walk pins the 24/28-byte ABI and the shape/extent refusals (upstream carries no test in the file). The `Experts` device struct (its tfq5 table and layer store, load, forward) rides the tfq5 device tranche. |
| `families/qwen4/metal_exlr8.zig` (the sources) | ~2 | `crates/qwen4/src/metal_exlr8.rs` | `SOURCE` (the codebook header then the projection kernel text) and `JOBS_SOURCE` (the host prefix, the const/write defines, then the family's select and jobs kernels), assembled from upstream's byte-identical kernel files now copied into `kernels/metal/core/exlr8_{codebooks.h,projection.metal}` and `kernels/metal/qwen4/exlr8_jobs.{h,metal}`. A walk pins the kernel names and the prefix order. The `Experts` alias and the `Kernels` struct (six pipelines, checked bindings, the encodes) ride the Metal device tranche. |
| `families/qwen4/limits_sources.zig` (the fault scan, `moe_source`, `moe`, the EXL8/MoE dispatch) | ~20 | `crates/qwen4/src/limits_sources.rs` | The label's four fault words mapped to the QSA control, `moe_source` (`Q4_MOE_TOP` then the family's `moe_route.metal`, copied byte-identical to `kernels/metal/qwen4/`), `moe` (the fault define prepended) and `source`'s EXL8 (the jobs source) and MoE branches. The `hc`, `gdn`, `ple` and `qsa` label families are a marked `Unported` refusal until their source generators land (TODO(upstream: limits_sources.zig:17)); a walk pins the two live branches, the fault scan and both refusals. |

## Ported (Phase 3, six-hundred-twentieth tranche of the synced census -- the EXL8 tranche's Rust-skill review)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/exlr8_runtime.zig`, `metal_experts.zig`, `metal_exlr8.zig`, `limits_sources.zig` (review of the 619th tranche) | -- | `crates/qwen4/src/exlr8_{runtime,pack}.rs`, `crates/qwen4/src/{metal_experts,metal_exlr8,limits_sources}.rs` | The nine loaded Rust skills applied as a review pass, its findings fixed: every kernel and `forward` tensor operand is now read by reference (upstream's Zig copies become borrows, so the router's ids and weights are no longer handle-cloned to satisfy the two uses), `BufferLen` is crate-private with its `is_empty` pairing documented, the repeated 128-row and 40-layer literals are the named `MAX_ROWS`/`LAYERS` bounds, the planted-kernel walk uses a fresh runtime instead of resetting the call counter, `limits_sources`' production tells the four unported families from an unknown launch, and the four files are rustfmt-clean. No unsafe was added (the audit finds none); the two library `expect`s are the constant-table arithmetic with their `# Panics` docs. Qwen4 141/0, workspace 1770/0, strict all-target clippy clean, `cargo check --workspace` passing, no doc warnings from the touched files. |

## Ported (Phase 3, six-hundred-twenty-first tranche of the synced census -- the Metal queue epochs and command session)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `metal/queue_epoch.zig` | 146 | `crates/metal/src/queue_epoch.rs` | The command-queue epoch tracker whole: the bounded **`Config`** (3 recoveries per 60 s), the queue **`State`** (active/faulted/quarantined), the inline **`FaultRecord`** (128-byte reason, 64-byte label, accessors, safe across pool teardown), the monotonic host clock (an `Instant` anchor), and **`EpochTracker`** -- stale-handle rejection, fault recording against the current epoch only, sliding-window pruning, the recovery admission that trips permanent quarantine at the cap, attempt recording, and the epoch-advancing complete. Walks mirror the tracker sequences upstream's session tests drive (stale rejection and truncation, the cap and the sliding window, timeout attempts without an epoch advance, the clock). |
| `metal/command_session.zig` | 264 | `crates/metal/src/command_session.rs` | The command session whole over the metal crate's [`Metal`] surface (upstream's comptime `M`): the pending list and epoch-tagged submissions, **`begin`/`begin_tagged`** (poll then health, the pool and retained buffer), the once-opened encoder and its per-submission form, **`submit`/`submit_for`**, **`cut`**, **`discard`**, **`copy`/`zero`** (an owned buffer opened and submitted around the blit) with their submission forms, **`retire`** (waits, terminal status, reason capture before release, fault recording, poisoning), **`poll`**, **`drain`**, **`recover`/`recover_at`** (the breaker, discard and retirement, the queue replacement with the residency rebind hook, the epoch bump) and **`deinit`**. Upstream's ten session walks are mirrored over a fake Metal surface (fault/poison/recover/rebind/stale, the breaker, the sliding window, the timeout paths, telemetry before release, hidden reason, drain after a polled fault, read authorization, healthy-recovery refusal) plus the tracker's four. The real Metal instantiation rides the owning-pass design (ADR-034/035). Gate: metal 35/0, workspace 1784/0, strict all-target clippy clean, `cargo check --workspace` passing. |

## Ported (Phase 3, six-hundred-twenty-second tranche of the synced census -- the command session's Metal surface)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `metal/command_session.zig` (the Metal instantiation), `metal/command.zig:157,178` (`waitWithin`, `status`) | -- | `crates/metal/src/command_session_metal.rs`, `crates/metal/src/sync.rs` (extended), `crates/metal/src/command_session.rs` (the encoder borrow) | The generic session instantiated over the port's real Metal types (ADR-034/035): `MetalSurface` binds the retained command buffer, the owning compute pass, the blit encoder, the engine queue and backend buffers (the encode scope keeps its own pool), and the command buffer gained upstream's `status` and polling `waitWithin`. The session's encoder is now handed out by borrow, since the owning pass is not copyable. A live GPU-gated walk runs on this Mac's queue: a zero-length copy opens nothing, a real copy and fill read back through `drain`, and a cut reports its span and reopens. Gate: metal 36/0, workspace 1785/0, strict all-target clippy clean, `cargo check --workspace` passing. |

## Ported (Phase 3, six-hundred-twenty-third tranche of the synced census -- the TFQ5 PWV5 table and records)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tfq5_tables.zig` | 263 | `crates/core/src/tfq5_tables.rs` | The two canonical 2048-entry normal bin-mean LUTs (FP16 and OCP E4M3FN), copied literal for literal. |
| `core/tfq5_format.zig` (first part: constants, records, rate arithmetic, `buildCanonicalPwV5`, `validatePwV5Tables`) | ~250 | `crates/core/src/tfq5_format.rs` | The v5 wire constants (magics, version, 16 KiB alignment, LUT geometry and flags, the frozen PWV5/payload hashes), the **`PwV5Header`**, **`Tfp5Header`** and **`Tfp5TensorMeta`** records read by explicit little-endian access (the meta's name and orig-r/c/su/sv/mixed accessors), **`PwV5TablesInfo`**, **`RateParams`**, the **`Error`** set, the alignment/rate/matrix arithmetic (`alignUp16k`, `validRateX2`, `rateParams`, `matScales`, `tensorU32Words`, `optimalCbScale`), and the canonical table builder with its validator (magic, parameters, finite LUT entries, payload XXH64). Upstream's canonical-table walk passes with the frozen hashes and the LUT sign symmetry, plus its corruption walk (short buffer, bad magic, edited LUT, non-finite entry re-hashed) and a record/rate walk. The `TFP5` shard validator (with the mixed-rate module) and the decode reference follow. Gate: core 409/0, workspace 1788/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-twenty-fourth tranche of the synced census -- the TFQ5 shard validator and mixed-rate tables)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tfq5_mixed.zig` (the validation half) | ~150 | `crates/core/src/tfq5_mixed.rs` | The mixed-rate table: **`RowblkMeta`**, **`alignUp8`**, **`rowblkMetaBytes`**, **`validateRowblkMeta`** (geometry, alignment, bounds, zero padding, per-row-block rates and running word offsets against the tensor's count), **`packRowblkMeta`** (the canonical table), **`susvUsedEnd`**, **`checkBlockMetaTablesDisjoint`** over the ported `tfq_ranges::first_shared`, and **`checkBlockMetaNonOverlap`** against every section. The dequantize/matvec references and the expert metadata follow. |
| `core/tfq5_format.zig` (the `Tfp5Shard` accessors and `validateTfp5Shard`) | ~120 | `crates/core/src/tfq5_format.rs` (extended) | The validated shard with private sections: **`find`**, **`tensorWords`/`tensorScales`/`tensorSu`/`tensorSv`** as checked wire-byte views, and **`rowblkMeta`**; the validator walks the header, 16 KiB section alignment and bounds, the parsed metadata, every mixed and fixed tensor's geometry, rate, word counts, su/sv offsets and per-tensor XXH64, then the tables' disjointness. Upstream's shard walk (test 5, with a local fixture in place of the frozen block vector) and the mixed-table sharing walk (test 8) pass. Gate: core 411/0, workspace 1790/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-twenty-fifth tranche of the synced census -- the TFQ5 Metal MoE records and pipelines)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tfq5_metal.zig` (the MoE half) | ~120 | `crates/core/src/tfq5_metal.rs` | The device records -- **`Ref`**, **`Weight`** (with `isMixed`), **`MoeLayer`**, **`MoeParams`** -- and **`MoePipelines`** (the fused gate/up+swiglu, down and own-picks pipelines compiled from `tfq5_moe.metal`, copied byte-identical into `kernels/metal/core/`, with the 256-thread limit checked), plus **`encodeMoe`** (the geometry gate, the parameter record, both dispatches with their buffers) and **`encodeOwnPicks`**. The pipelines are released by their drop. Walks: the 48-byte argument layout, a live GPU compile of all three pipelines with the thread limits, and the geometry gate refusing before any encoding (upstream's only test in the file is the Split-K heuristic). The dense/prompt pipelines and the store follow. Gate: core 414/0, workspace 1793/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-twenty-sixth tranche of the synced census -- the TFQ5 expert range, MoE metadata and Metal store)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tfq_tp.zig` (the `Range` record and `computeExpertRange`) | ~20 | `crates/core/src/tfq_tp.rs` | The 128-alignment constant, the **`TpError`** set, **`Range`** (end, block start/count, full check) and **`computeExpertRange`** (an even expert split for a TP rank). Upstream's uneven-split refusal passes plus the even range the store slices with. |
| `core/tfq5_mixed.zig` (`ExpertMeta`, `MoeProj`, `MoeActMode`, `parseMoeTensorName`, `buildMoeMetas`) | ~80 | `crates/core/src/tfq5_mixed.rs` (extended) | The 80-byte **`ExpertMeta`** with its native-order byte serializer (checked against the struct's own field offsets), the projection and activation enums with their backing ints, the name parser for the compact, HuggingFace and w-spellings (upstream test 6), and **`buildMoeMetas`** -- the shard validated per expert, each projection's shape checked, the su/sv flags packed, and every expert required to carry all three. A synthetic three-projection shard walks the pack and its refusals. |
| `core/tfq5_metal_store.zig` | 291 | `crates/core/src/tfq5_metal_store.rs` | The Metal shard loader: **`canonicalName`**, **`hasTables`/`hasDense`**, **`findMoeShard`/`hasMoeLayer`**, **`loadTables`** (the canonical PWV5 validated and uploaded), **`Tfp5MetalStore`** (`loadDir` over the sorted dense shards, `addFile` mapping and validating each shard into shared buffers, the mixed row-block tables uploaded, the canonical-name tensor map with duplicates refused, `get`, `residentBytes`) and **`loadMoeLayerRank`** (the TP range, the shard validated, `buildMoeMetas`, the four buffers and the `MoeLayer` view). A live GPU walk loads a temp directory's tables, dense and MoE shards, finds a tensor under every spelling, slices the MoE layer, refuses a bad TP world, and refuses a corrupted shard. The shared TFQ5 fixtures moved into `tfq5_fixtures.rs`. Gate: core 419/0, workspace 1798/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-twenty-seventh tranche of the synced census -- the Qwen4 routed-expert owner over the TFQ5 store)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/metal_experts.zig` (the `Experts` owner) | ~90 | `crates/qwen4/src/metal_experts.rs` (extended) | **`Shape`** (the routed geometry with its packed-router admission, from a config or explicit), **`LoadError`/`ForwardError`**, and **`Experts`** -- its **`load`** (the canonical TFQ5 tables, the fused MoE pipelines, the `q4_route`/`q4_mix` pipelines with the thread limits, then every layer's TP-sliced packed experts, a missing shard recorded through the problem) and **`forward`** (the layer gate, the routed tensor checks, the `Route` record and dispatch, the fused `encodeMoe`, then the `Mix` record and dispatch). `moe_quant::shape` no longer demands `Copy` of the tensor's buffer, which the refcounted Metal handle is not. A live GPU walk loads a synthetic 256-expert shard and runs route -> fused experts -> mix end to end, and refuses a layer past the loaded ones. Gate: qwen4 142/0, workspace 1799/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-twenty-eighth tranche of the synced census -- the Metal EXL8 kernels)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/metal_exlr8.zig` (the `Kernels` half) | ~100 | `crates/qwen4/src/metal_exlr8.rs` (extended) | **`MetalExlr8`**, the arena backend over the ported command session (buffers from the device, an open compute pass across the runtime's kernels, `finish` submitting and draining), **`Exlr8Kernels`** implementing the runtime's `Kernels` over it -- `init` compiles the projection, routing and jobs sources and checks every thread limit, then **route**, **mix**, **jobs**, **rotate**, **project** and **combine** with upstream's exact buffers, parameters and dispatches -- and the runtime's `Experts` alias. The gated activation is the one marked stub (`Qwen4HcSourceUnported`) until `metal_hc.zig`'s source generation lands. A live GPU walk compiles all six pipelines, opens the scratch table through the backend, and runs the router (every pick a valid expert) and the mixture. Gate: qwen4 143/0, workspace 1800/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-twenty-ninth tranche of the synced census -- the Qwen4 HC activation source and pipelines)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/metal_hc.zig` | 90 | `crates/qwen4/src/metal_hc.rs`, `crates/qwen4/src/metal_exlr8.rs` (the completed `swiglu`), `crates/qwen4/src/limits_sources.rs` (the HC branch) | The geometry-checked HC activation: the prompt glue (`stream_rinv.metal` copied byte-identical, then `fn_prompt.metal`) and the recorded kernel, **`source`** validating the geometry and specializing through the ported `hybrid_hc_sources::metal` (with an explicit bridge for the pinned kernel revision that names `pf_rinv` while the generator extracts `stream_rinv`), **`Kernels`** compiling the four controlled pipelines with the 256-thread and SIMD-32 checks, **`View`**, and **`encode`/`testEncode`** over the checked ranges for `sum`, `norm`, `mix` and `act`, with the encoder's byte binding. This completes `metal_exlr8`'s gated activation (`swiglu` now dispatches the HC `act` op when the HC kernels are loaded, refusing by name otherwise) and lets `limits_sources` produce and fault the `qwen4-native hc` source. Two live GPU walks: the HC source compiles and the activation encodes, and the EXL8 kernels' `swiglu` writes the activation over a filled buffer. Gate: qwen4 145/0, workspace 1802/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-thirty-first tranche of the synced census -- the TFQ5 reference decode)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tfq5_format.zig` (the reference half) | ~160 | `crates/core/src/tfq5_format.rs` (extended) | **`Coord`/`placement`** (the MMA m16n8k16 map), **`packTileSymbols`** (MSB-first symbol packing), the virtual-word seed, **`decodeTileStatesLane`** (the exact lane-parallel state extraction), **`lutIndex`**, **`decodeTileFp16Bits`**, **`fwht128`/`fwht128_2d`** (orthonormal Sylvester), **`dequantizeBlock128`** (the tc8-major super-block and its 2D transform), **`dequantizeMatrix`** (blocks plus su/sv) and **`matvecRef`** (the factored `sv * H (sum S Q (H (su * x)))`). fp16 values reuse the ported exact `exl3_format::f64_of_f16_bits`. Walks mirror upstream tests 2-4 as their independent properties: the packed symbols round-trip to the forward-shift states at all eight rates (test 3), the tile decode is the LUT at the MMA placement bijection (test 2's tile half), and the factored matvec equals the dense dequantization dotted with the input (test 4's parity assertion). The frozen vectors stay upstream. |
| `core/tfq5_mixed.zig` (`checkMixedLayout`, `dequantizeMixed`, `matvecRefMixed`) | ~120 | `crates/core/src/tfq5_mixed.rs` (extended) | The mixed-rate layout check (rates against a running word count), the block-wise dense dequantization with su/sv, and the factored matvec, walking the same dense-dot parity over rates 3/6/10 (upstream test 4's mixed half). Gate: core 425/0, workspace 1806/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-thirty-second tranche of the synced census -- the TFQ5 dense decode pipelines and launch)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tfq5_metal.zig` (the dense half so far) | ~180 | `crates/core/src/tfq5_metal.rs` (extended) | **`Params`** (the 32-byte launch record), **`pickSplitK`** (upstream's only test, mirrored exactly), the flag word, and **`Pipelines`** -- the fragment-inlined `tfq5.metal` source (copied byte-identical) compiled into its twenty-two pipelines (the FWHT, the sv reduction, the eight decode1/decode4/prompt-NAX each and the three mixed) with upstream's SIMD-32 and 256-thread checks -- plus **`LaunchError`**, **`encodeDecode`** (the uniform or mixed Split-K dispatch, the automatic factor, the partials requirement, the reduce pass) and **`encodeDecodeMixed`**. Walks: the Split-K table, the record layout, a live GPU compile of every pipeline, and one real dense decode dispatch whose zero input reads back zero, with the geometry and missing-partials refusals. The prompt launches and the dense matvec follow. Gate: core 429/0, workspace 1810/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-thirty-third tranche of the synced census -- the TFQ5 prompt launches)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tfq5_metal.zig` (the prompt launches) | ~100 | `crates/core/src/tfq5_metal.rs` (extended) | **`encodePromptNax`** and **`encodePromptNaxMixed`**: the rate/geometry gates, the `su` FWHT-128 rotation into `x_rot`, then the BM=64, BN=128 NAX prefill (with the mixed tensor's row-block tables bound). A live GPU walk dispatches both stages for a 128x128 rate-6 tensor and waits with a timeout, and the geometry gate refuses first; the buffers are oversized so the 64-row block cannot over-read. Upstream carries no test in the file beyond the Split-K heuristic. **With this `core/tfq5_metal.zig` is whole** (records, Split-K, pipelines, dense decode, prompt, MoE, own-picks). Gate: core 430/0, workspace 1811/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-thirty-fourth tranche of the synced census -- the QSA and PLE production sources)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/metal_attention_source.zig` (the source half) | ~90 | `crates/qwen4/src/metal_attention_source.rs` (extended) | The six embedded QSA kernels (copied byte-identical) and **`from`**: each reserved kernel renamed, the geometry constants (NQ/NKV/RD/PW/NI, the pool ratio's four edits, HI/TOP, KW from the ids, the select ratio's two-occurrence replacement plus its four single edits, H/KVH and the token-major cache strides, the merge's gating and redundant PW line), and the rotary frequency. A walk with a non-default geometry pins every constant, the six names, the removed gating and the geometry refusal (upstream carries no test in the file). |
| `families/qwen4/metal_ple.zig` (the source half) | ~40 | `crates/qwen4/src/metal_ple.rs` | The two embedded PLE kernels (copied byte-identical) and **`from`**: the HC geometry gate, the PLE geometry gate, S/D/TAPS/DIL specialized in both kernels, the precise-sqrt scale and the torch-SiLU rounding. The `Kernels` struct (pipelines and the two encodes) rides the Metal device tranche. A walk over the native-dense fixture pins the constants and both edits. |
| `families/qwen4/limits_sources.zig` (the QSA/PLE branches) | ~15 | `crates/qwen4/src/limits_sources.rs` (extended) | The QSA production (the served geometry) with its scores/selection/attention/frontend control transform, and the PLE production (the fixture config at 5120x8) with its Metal control transform. Only the `gdn` family remains a marked refusal. The probe walk covers both branches and a QSA fault. Gate: qwen4 147/0, workspace 1813/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-thirty-fifth tranche of the synced census -- the GDN production source)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/limits_sources.zig` (the GDN branch) | ~10 | `crates/qwen4/src/limits_sources.rs` (extended) | The GDN production through the already-ported flashnext **`Gdn::metal`** (the embedded `fn_gdn.metal` and `q4_gdn_step` text, 16 keys by 48 values, the `gdn-sigmoid` label selecting the sigmoid activation) and its **Metal control transform**. With this every label family of `limits_sources` is live: hc, qsa, ple, gdn, moe and exlr8. The probe walk covers the GDN production, its sigmoid variant and a fault. Gate: qwen4 147/0, workspace 1813/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-thirty-sixth tranche of the synced census -- the PLE kernels' device half)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/metal_ple.zig` (the `Kernels` half) | ~70 | `crates/qwen4/src/metal_ple.rs` (extended), `crates/qwen4/src/metal_exlr8.rs` (the session access) | The **`Session`** trait (the device, a compute-encoder scope and the blit copy) implemented by the EXL8 Metal backend, **`View`**, and **`Kernels`**: the two pipelines compiled from the source with the control transform and the 256-thread/SIMD-32 checks, plus **`encode`/`testEncode`** -- the eleven views checked for device, span, size, alignment, and the four staging/output views checked against every alias, then the gate launch, the two staging copies, the convolution launch and the per-row tail copies, with the repeat control bound. A live GPU walk compiles both pipelines, runs both launches and the copies over sized zero buffers, and refuses an empty row and an aliased staging view. **With this `core`'s PLE is whole**: `metal_ple.zig` is fully ported. Gate: qwen4 148/0, workspace 1814/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-thirty-seventh tranche of the synced census -- the KV pages' device half)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/metal_kv_pages.zig` (the device half) | ~140 | `crates/core/src/metal_kv_pages.rs` (extended), `crates/metal/src/device.rs` (`maxBufferLength`) | The arena and the page tables over Metal buffers, macOS-gated so the host walks stay portable: **`Arena::initDevice`** (one shared buffer, the device's longest buffer checked), **`Tables::initDevice`/`on`** (the shared table buffer, the host mirror written through on every table write and share swap), **`Pages::initDevice`** and **`Pages::initIn`** (a family's own arena/table buffers, their byte sizes checked), and the **`ADDRESS_MSL`** source (`kv_pages.h`, copied byte-identical) with its `TF_PAGE_TOKENS` walk. A live GPU walk covers a device-backed lane and reads its table back out of the shared buffer, then a family-buffer pool and a short-buffer refusal. `Device` gained upstream's `maxBufferLength`. Gate: core 432/0, workspace 1816/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-thirty-eighth tranche of the synced census -- the CUDA shared buffer owner and the arena backend)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cuda/memory.zig` (the ownership shape) | -- | `crates/cuda/src/memory.rs` (extended) | The port's **`Shared<T>`** -- cloneable handles over one value, released by the value's own drop at the last handle -- and the idempotent **`DeviceBuffer::free`** (the pointer cleared, so an explicit release followed by the owner's drop cannot double-free). Host walk: two handles share one counted value, released exactly once at the last drop. |
| `families/qwen4/cuda_storage.zig` (the arena `Backend`) | -- | `crates/qwen4/src/cuda_storage.rs` (extended) | The arena backend over `Shared<DeviceBuffer>`: the allocation size, the infallible allocation (a device failure panics, documented), the stream drain and the handle release. The context-gate walk still passes without a CUDA device; the device path stays hardware-gated. `cuda_experts`' `Experts` remains blocked on the TFQ5 CUDA store and pipelines. Gate: cuda 30/0, workspace 1817/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-thirty-ninth tranche of the synced census -- the TFQ5 mixed expert references)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tfq5_mixed.zig` (`roundBf16F64`, `moeActivateF64`, `moeExpertRef`) | ~110 | `crates/core/src/tfq5_mixed.rs` (extended) | The bf16 rounding step, the three-mode SwiGLU activation (clamp with its limit, plain, tanh softcap with both caps) and one expert's whole reference -- the gate/up projections at their own rates and su/sv vectors, the activation, then the down projection. Walks: every activation mode against its formula (including the zero limit) and the expert reference against the hand-composed dense path (three `dequantizeMatrix` projections, dot, activate, dot) over a nonzero shard. **With this `core/tfq5_mixed.zig` is whole.** Gate: core 434/0, workspace 1819/0, strict all-target clippy clean. |

## Reconciled (Phase 3, six-hundred-fortieth tranche of the synced census -- the Gemma 4 family)

The family's ported modules were checked declaration by declaration against the upstream Zig sources:

| Upstream | Lines | Rust | Result |
|---|---|---|---|
| `families/gemma4/config.zig` | 530 | `crates/gemma4/src/config.rs` | The host content whole: the constants, the three geometries (31B, 12B, E4B), `max_layers`, the refusal set, the admitted config, the parse and every walk. The map's earlier ranges (:4-63, 72-263, 271-326, 391-514) understated it -- the E4B geometry and bound (:64-71), the fixture helpers (:327-390) and the head-dim/RoPE walk (:515-530) are all present. |
| `families/gemma4/widths.zig` | 223 | `crates/gemma4/src/widths.rs` | Every declaration: `Widths`, the module names, the bit widths, the group, the fast width, `allFast` (`all_fast`), `read`/`readable`, `named`, `optional`, the per-layer input width and the test table helpers. One API gap found and fixed: upstream exports `Width` (`widths.zig:6`); the port imported the core type privately, now `pub use`d. |
| `families/gemma4/fused_lane.zig` (:15-32) | 89 | `crates/gemma4/src/fused_lane.rs` | The launch shape only; the kernel side is the device tranche. |
| `families/gemma4/image.zig` (:4-53) | 117 | `crates/gemma4/src/image.rs` | The geometry and budget half; the processor's rest follows. |

The remaining **58 non-test upstream files** (of 73 files and 16,172 lines with tests: weights, backend, plan, forward, state, prompt, vision, snapshots, assistant, dflash and the CUDA/XPU variants) are unported, so the family is not complete. The crate is 25/0, workspace 1819/0, strict all-target clippy clean.

## Reconciled (Phase 3, six-hundred-forty-first tranche of the synced census -- the Inkling 2 family)

| Upstream | Lines | Rust | Result |
|---|---|---|---|
| `families/inkling2/prefill_warm.zig` | 26 | `crates/inkling2/src/prefill_warm.rs` | Every declaration: `chunkNeedsTaps`, `reachedLastRow`, `tailStart`, `takeRows` (snake-cased). No gap. |
| `families/inkling2/q8_pack.zig` | 129 | `crates/inkling2/src/q8_pack.rs` | Every declaration: `group`, `packTileReg8`, `packTileReg8Rows`, `regOrder8`; the port adds its `InvalidShape` error type for Zig's inferred set. No gap. |

The remaining **115 upstream files** of the family's 117 are unported. The crate is 5/0, workspace 1819/0, strict all-target clippy clean.

## Reconciled (Phase 3, six-hundred-forty-second tranche of the synced census -- the HY4 Flash family)

| Upstream | Lines | Rust | Result |
|---|---|---|---|
| `families/hy4_flash/index_groups.zig` | 61 | `crates/hy4flash/src/index_groups.rs` | Every declaration: `Append`, `Frontier`, `PoolShape`, `slots` (`SLOTS`); the port adds its `Error` type. No gap. |
| `families/hy4_flash/route_window.zig` | 22 | `crates/hy4flash/src/route_window.rs` | `max_rows`/`prompt_rows` (`MAX_ROWS`/`PROMPT_ROWS`). No gap. |
| `families/hy4_flash/dfly2_inputs.zig` | 58 | `crates/hy4flash/src/dfly2_inputs.rs` | `Frame`, `default_local_window`, `prepare`, `reuseIndices` (snake-cased); the port adds its `Error` type. No gap. |

The remaining **81 upstream files** of the family's 84 are unported. The crate is 5/0, workspace 1819/0, strict all-target clippy clean.

## Ported (Phase 3, six-hundred-forty-third tranche of the synced census -- the CUDA TFQ5 host records)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `core/tfq_tp.zig` (`validateAlignedSlice`, `Tfq5ColSpan`, `colSpanTfq5`) | ~40 | `crates/core/src/tfq_tp.rs` (extended) | The aligned-slice admission with its named refusals, the zero-copy Col-TP span record, and the span arithmetic over the row blocks' words and scales (`rateParams` for the block width). A walk pins the refusals, one span's words/scales/sv offset, and a bad rate. |
| `cuda/tfq5.zig` (the host half so far) | ~50 | `crates/cuda/src/tfq5.rs` | **`DenseWeight`** (the device addresses, dimensions and rate) with **`isMixed`** and the zero-copy **`sliceRows`** Col-TP view for uniform and mixed tensors, and **`pickSplitK`** (the SM-saturating Split-K factor). Upstream's own test (tfq5.zig:509) is mirrored exactly: both slices' offsets, the alignment refusal and the heuristic table. The compiled kernels and launches follow. |
| `cuda/tfq5_moe.zig` (`ActScratch`) | ~10 | `crates/cuda/src/tfq5_moe.rs` | The reserved activation scratch and **`rowCapacity`** (whole rows for a pick count and intermediate width, refusing unreserved scratch). Upstream's own test (tfq5_moe.zig:500) is mirrored. The layer upload and launches follow. |

`tensorfold-cuda` gained the `tensorfold-core` dependency (upstream's `cuda` imports the TFQ5 format from core). Gate: cuda 32/0, core 436/0, workspace 1822/0, strict all-target clippy clean.

## Ported (Phase 3, six-hundred-forty-fourth tranche of the synced census -- the CUDA TFQ5 MoE host records)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cuda/tfq5_moe.zig` (the host half so far) | ~40 | `crates/cuda/src/tfq5_moe.rs` (extended) | **`MoeLayer`** (the device addresses, dimensions and expert range), **`expertSlice`** (the even EP-in-TP partition with the remainder on the first ranks and the empty-partition refusal), the directory discovery (**`hasTables`**, **`hasDense`**, **`findMoeShard`** for both `moe_L{ll}` and `moe_L{layer}` spellings, **`hasMoeLayer`**) and the already-ported **`ActScratch`**. Walks: the rank table with its refusals, and the discovery over a temp directory with both spellings and without the tables file (upstream carries no walk of the discovery). The compiled `Kernels`, `UploadedTables`/`uploadTables`, the layer upload and `launchMoeWithScratch` remain device-gated, and with them `cuda_experts`' `Experts`. Gate: cuda 34/0, workspace 1824/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-forty-fifth tranche of the synced census -- the CUDA TFQ5 launch planning and table record)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cuda/tfq5.zig` (`UploadedTables`) + `cuda/tfq5_moe.zig` (`launchMoeWithScratch`'s planning) | ~60 | `crates/cuda/src/tfq5.rs`, `crates/cuda/src/tfq5_moe.rs` (extended) | **`UploadedTables<B>`** over an **`Address`** buffer (the FP16 and E4M3 LUT pointers at the wire offsets; `DeviceBuffer` is the real address source) and **`MoePlan`/`MoeChunk`** -- the geometry gate, the scratch row capacity, the element sizes and flags, and the chunked offsets (input, picks, expert output, slots) every launch iteration uses, with checked address arithmetic. Walks: the LUT pointers over a fake address, and a five-row plan at capacity two (three chunks, their offsets and slots) plus the unreserved-scratch and bad-geometry refusals. The compiled `Kernels`, the table upload, the two launches and `cuda_experts`' `Experts` remain device-gated. Gate: cuda 36/0, workspace 1826/0, strict all-target clippy clean. |

## Reconciled (Phase 3, six-hundred-forty-sixth tranche of the synced census -- the DeepSeek-V4.1 family)

| Upstream | Lines | Rust | Result |
|---|---|---|---|
| `families/deepseek_v41/checkpoint_metadata.zig` | 30 | `crates/deepseekv41/src/checkpoint_metadata.rs` | Every declaration. No gap. |
| `families/deepseek_v41/config_number.zig` | 62 | `crates/deepseekv41/src/config_number.rs` | Every declaration (`numberText` is `number_text`). No gap. |
| `families/deepseek_v41/engram_discovery.zig` | 88 | `crates/deepseekv41/src/engram_discovery.rs` | Every declaration. No gap. |
| `families/deepseek_v41/greedy.zig` | 69 | `crates/deepseekv41/src/greedy.rs` | Every declaration. No gap. |
| `families/deepseek_v41/lockstep.zig` | 108 | `crates/deepseekv41/src/lockstep.rs` | Every declaration (`Agree` is a trait, `isFatal` is `is_fatal`). No gap. |
| `families/deepseek_v41/serve_line.zig` | 116 | `crates/deepseekv41/src/serve_line.rs` | Every declaration; shape notes: upstream's `Get` fn pointer is `&dyn Fn`, and its anonymous comm record is the named `CommSetting`. |
| `families/deepseek_v41/target_masks.zig` | 11 | `crates/deepseekv41/src/target_masks.rs` | Every declaration. No gap. |

The remaining **262 upstream files** of the family's 269 are unported. The crate (1,051 Rust lines) is 10/0, workspace 1826/0, strict all-target clippy clean.

## Reconciled (Phase 3, six-hundred-forty-seventh tranche of the synced census -- the Qwen3.8-27B family)

The crate's **70 modules (21,023 Rust lines)** were swept against the family's **115 upstream Zig files** by public declaration.

- **33 modules pair uniquely** by file name with an upstream file. **36 do not** -- upstream splits one Rust module across files or vice versa (`weights`, `session`, `forward`, `state`, `snapshot`, ...); the per-row entries above carry their correspondence.
- Of the uniquely paired modules, **fourteen reconcile completely**: `attention_join`, `attention_memory`, `attention_plan_masks`, `runtime_lattice`, `flight_fallback`, `gdn_hook`, `kv_grow`, `mtp_widths`, `prompt_marks`, `quant_schedule`, `round_fingerprint`, `slot_pages`, `tap_gather`, `tied_head` -- every upstream public declaration is present, under the Rust's `snake_case` or `SCREAMING_SNAKE` name.
- The other nineteen paired modules' absent names sit in the device-side members the map already records as deferred (`gpu_frame`, `gpu_weights`, `quant_gpu`, `gdn_pool_gpu`, `decode_round`, the dflash runtime model/frame/backend/context/head/selector, `myelin_open`'s `bind`) or in host halves still in progress. The spot-checked apparent gaps (`numberText`, `Agree`, `isFatal`, `limit`, `flag`, `stored_head`) are all present under their Rust shapes; `unstack` is a test fake's method.

The crate is 151/0, workspace 1826/0, strict all-target clippy clean.

## Reconciled (Phase 3, six-hundred-forty-eighth tranche of the synced census -- the Qwen3.5 family)

The crate's **24 modules (7,268 Rust lines)** swept against the family's **283 upstream Zig files**, scoped to `families/qwen3_5`.

- **15 modules pair uniquely**: nine reconcile completely (`config_checks`, `cuda_request_starts`, `draft_prior`, `loader`, `loop_arith`, `projection`, `qualify`, `slicing`, `snapshot`); six differ only in teardown members (`checkpoint`/`host`/`shard`/`table`'s `close`/`deinit`, `kernels`' `libraries`/`deinit`, `model`'s `deinit`), which Rust owns as `Drop` -- a recorded shape difference, not a gap.
- **8 names pair ambiguously** (`backend`, `config`, `forward`, `spec`, `state`, `weights`, `weights_config`, `weights_modelopt`): upstream's subdirectories hold same-named files, and the map's qwen35 rows carry their correspondence.
- **No missing public export was found.**

The crate is 43/0, workspace 1826/0, strict all-target clippy clean.

## Reconciled (Phase 3, six-hundred-forty-ninth tranche of the synced census -- the GLM-5.3-Flash family)

The crate's **30 modules (14,428 Rust lines)** swept against the family's **258 upstream Zig files**, scoped to `families/glm`.

- **27 modules pair uniquely** with an upstream file; **ten reconcile completely**: `attn_check`, `cuda_mtp_chance`, `dflash_candidates`, `ep`, `learned_pair`, `mtp`, `plain_rounds`, `pool_move`, `prompt_input`, `snapshot_file`.
- The remaining paired modules' upstream-only names were classified. A number are present elsewhere in the crate (split across Rust modules: `deinit` as `Drop`, `profile`, `widen`, `kda_in`, ...). The genuinely absent ones are the device/engine members still recorded as deferred (`backend`'s prompt/peer/snapshot operations, `forward`'s records, `kernels`' pipeline names, `slots`' host operations, `weights`' views, ...) or whole engine functions (`checks`/`engine`'s `promptNll`).
- **One simple API gap was found and fixed**: `state.zig:152 selectWords` had no counterpart although `state_bytes` is ported; **`select_words`** now exists, with a walk.
- **3 names pair ambiguously** (`dsa_config`, `generated`, `test_checkpoint`); their map rows carry the correspondence.

The crate is 50/0, workspace 1827/0, strict all-target clippy clean.

## Reconciled (Phase 3, six-hundred-fiftieth tranche of the synced census -- the Nemotron 3.5 Lightning family)

The crate's **71 modules (28,324 Rust lines)** swept against the family's **189 upstream Zig files**, scoped to `families/nemotron`.

- **28 modules reconcile completely**: `config_bolt`, `config_types`, `copy_lanes`, `cuda_decode`, `cuda_drafts`, `cuda_dump`, `cuda_prompt_cuts`, `cuda_sampler`, `cuda_source`, `cuda_torch_ops`, `cuda_triton`, `glue_math`, `gpu_round`, `gpu_round_api`, `head_block`, `head_tree`, `learned`, `learned_prompts`, `limits`, `lora_zero_skip`, `mtp`, `prefill`, `prefill_kernels`, `prefill_mixers`, `round_depth`, `timing`, `train_back`, `tree`.
- **29 more pair uniquely but have absent names** -- the CUDA device halves recorded as deferred (`cuda_kernels`, `cuda_lanes`, `cuda_mtp`, `cuda_native`, `cuda_segments`, `cuda_state`, `cuda_weights`, ...) or host halves in progress (`encoder`, `kernels`, `layers`, `prefill_launch`, `simd_attention`, `slide`, `snapshot`, `state`, `train`, `train_ops`, `weights`, ...).
- **One simple API gap was found and fixed**: `glue_ref.zig:200 superTopk` was missing while its pick logic lived inline in `topk`. `pickRow` is now the shared `pick_row`, `super_topk` is ported over it, and a walk pins the pair ids and both weight modes (the existing router walk still passes).
- **13 names pair ambiguously** (`choice`, `cuda_memory`, `forward`, `model`, `error`, `kernel_sources`, `metal_host`, ...); their map rows carry the correspondence.

The crate is 73/0, workspace 1828/0, strict all-target clippy clean.

## Ported (Phase 3, six-hundred-fifty-first tranche of the synced census -- the CUDA TFQ5 dense launch plans)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cuda/tfq5.zig` (the dense launch host preludes) | ~120 | `crates/cuda/src/tfq5.rs` (extended) | **`Params`** (the 32-byte constant buffer), **`rateIndex`**, the **`DecodePlan`** (geometry gate, automatic or clamped Split-K factor, the `rows * n * split_k` partials need with its reservation refusal, the main dispatch and the reduce), the **`PrefillPlan`** (the staging capacity capped at 512 rows, element sizes, column blocks, each chunk's input/output offsets and its FWHT then GEMM dispatches with checked address arithmetic) and **`densePath`** (decode at eight rows or fewer, prefill above). Walk: the record layout, the rate table, the path switch, both plans' fields and dispatches, and the partials/staging refusals. The compiled `Kernels`, their loads and the launches remain device-gated. Gate: cuda 37/0, workspace 1829/0, strict all-target clippy clean. |

## Reconciled (Phase 3, six-hundred-fifty-second tranche of the synced census -- the Qwen4 family)

The crate's **69 modules (21,502 Rust lines)** swept against the family's **145 upstream Zig files**, scoped to `families/qwen4`.

- **60 modules reconcile completely**, including the EXL8 runtime and its Metal kernels, the arena, config, the MoE contract/geometry/quant, the QSA references and contracts, the control sources, the Metal storage/attention/draw, the weights reader and the native admission.
- **4 pair uniquely with absent names**: `cuda_experts` (`dispatchRoute`/`dispatchMix`, the device launchers), `cuda_gdn` (`loadControls`), `device_weights` (`measureFor`/`openFor`, the generic device wrappers) and `metal_tfq6` (`hasFirst`).
- **One simple API gap was found and fixed**: `metal_tfq6.zig:45 hasFirst` -- **`has_first`** now probes for `moe_L00.tffp6`, with a walk.
- **3 modules pair outside this family** (`hc_activation_cuda_impl`, `hc_pointwise_cuda_impl`, `weight_only_cuda_impl`): their upstream is under `core/`, already reconciled there.

The crate is 149/0, workspace 1830/0, strict all-target clippy clean.

## Reconciled (Phase 3, six-hundred-fifty-third tranche of the synced census -- the FlashNext family)

The crate's **70 modules (25,289 Rust lines)** swept against the family's **397 upstream Zig files**, scoped to `families/flashnext`.

- **54 modules reconcile completely**, including the FSR sources, `geometry_source`, the hybrid/GDN/PLE sources, `forward_graph`, `dense`, `weights` and `config`.
- **16 pair uniquely with genuinely absent names**, concentrated in device/source halves and host helpers still in progress (`engine_widths`, `gdn`, `index`, `load_admission`, `marks`, `pack`, `pack_io`, `pack_widen`, `replay`, `rows_w`, `shape`, `tfq3_check`, `variants`).
- **One module's API gap was fixed**: `shape.zig`'s derived accessors (`hcDownWidth`, `sspTiles`, `routerRows`, `expertSlots`, `pleKvpWidth`, `kvLayerBytesPerToken`, `pooledBytesPerBlock`, `attentionLayerCount`, `totalExpertLayers`, `defaultCapacity`) and the `of(id)` lookup were missing; all are now ported with a walk.
- **6 names pair outside or ambiguously** (`engine`, `generated_sources`, `prompt`, `snapshot`, `sources`, `tp_settings`).

The crate is 197/0, workspace 1831/0, strict all-target clippy clean.

## Ported (Phase 3, six-hundred-fifty-fourth tranche of the synced census -- the Nemotron draft coverage)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/nemotron/draft_ids.zig` (`Coverage`) | ~20 | `crates/nemotron/src/draft_ids.rs` (extended) | The draft vocabulary as a set and the 16-token window a draft decision reads: an id is a draft id when the context's last `RECENT` tokens are all in the set, an id past the vocabulary included as not covered. Upstream's coverage walk is mirrored exactly (empty and short contexts, the boundary token, the past-vocabulary id). Its `deinit` is the owner's drop. **With this `draft_ids.zig` is whole.** Gate: nemotron 74/0, workspace 1832/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-fifty-fifth tranche of the synced census -- the CUDA TFQ5 compiled-kernel record and table upload)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cuda/tfq5.zig` (`Kernels` record, `load`, `reserve`/`reserveMoe`; `uploadCanonicalTables`/`uploadTables`) | ~150 | `crates/cuda/src/tfq5.rs` (extended), `crates/cuda/src/kernels.rs` (the `tfq5` image) | The compiled-kernel record -- the module, the FWHT and sv reduction, every per-rate decode/prefill function, the three mixed ones and the three MoE ones -- with its rotation, partials and activation reservations grown by checked arithmetic. **`load` refuses `BuiltWithoutKernels` in a host-only build before touching the driver** (walked over the stub driver). The table path validates the 16 KiB file before any upload (`tablesBytes`, walked on a good, a corrupted and a short file) and uploads either the canonical table or the file's. The `tfq5` fatbin joins `kernels.rs`'s images. The launches and `cuda_experts`' `Experts` remain device-gated. Gate: cuda 38/0, workspace 1833/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-fifty-sixth tranche of the synced census -- the Gemma 4 tensor plan)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/gemma4/plan.zig` | 322 | `crates/gemma4/src/plan.rs` | The tensor plan whole: the checkpoint prefix, the **`Checkpoint`** trait (expect by name/type/shape, skip), **`Linear`** with its stored-shape check (MLX affine words/scales/biases or a BF16 weight, the width dividing the inputs), the **`Layer`**/**`LayerInput`**/**`Model`** records, **`layer`** (query/output/MLP widths, which layers own a cache and which read another's, the global v_proj rule, head dims, the per-layer input pair), **`model`** (the embedding, the stacked per-layer table and its projection), and **`check`** over every stored tensor, skipping the shared layers' k/v/k_norm. All five upstream walks are mirrored -- the tiny checkpoint passing with shared k/v unread, the BF16 gate and 8-bit projection changing only widths read, the missing/wrong tensors refused, the E4B ownership plan, and the dense geometries -- plus the non-dividing width refusal. Gate: gemma4 31/0, workspace 1839/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-fifty-seventh tranche of the synced census -- the Gemma 4 per-layer inputs)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/gemma4/layer_input.zig` | 292 | `crates/gemma4/src/layer_input.rs` | The E-series per-layer inputs at MLX's bf16 steps: the two `simd_sum` butterflies, MLX 0.32.4's one-row bf16 matmul, the in-place row RMS with the correct rsqrt, the subnormal-flushed `gelu`/`geglu`, **`inputs`** (the projected row, its norm and the table mix) and **`apply`** (gate, projection, post norm, residual scale) over the ported weights, plus the float64 **`Ref`** with its one skipped-rounding control and the **`spread`** statistic. Both upstream walks are mirrored -- the worst column, aggregate RMS and differing count against the reference, and the control differing far more -- with the fixture over the port's SplitMix64 generator (Zig's DefaultPrng stream is not reproduced, recorded). Gate: gemma4 33/0, workspace 1841/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-fifty-eighth tranche of the synced census -- the CUDA routed launches' argument packing)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen4/cuda_experts.zig` (`dispatchRoute`, `dispatchMix`) | ~20 | `crates/qwen4/src/cuda_experts.rs` (extended) | The **`Launcher`** trait (upstream's comptime `C`: the argument sink, the address and u32 words, the launch) and the two dispatches -- route packs the scores/ids/weights addresses and launches one thread a row; mix packs the experts/weights/shared/gate/out addresses plus the width and launches 128 threads a row at `(width+127)/128` by rows. A fake launcher walks both, pinning the argument order, grid, block and stream (upstream carries no walk of these). The `Experts` device struct remains on the TFQ5 CUDA store/pipelines. Gate: qwen4 150/0, workspace 1842/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-fifty-ninth tranche of the synced census -- the Gemma 4 state sizing)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/gemma4/state.zig` (the host half) | ~30 | `crates/gemma4/src/state.rs` | The window constants (16 verify rows, 128 prompt rows, 8 meta ints, a 512-row chunk, the sliding ring = window + chunk), **`slotsOf`** (the ring on a sliding layer, the capacity on a global one), **`cacheBytes`** (the logits plus every layer's two K/V buffers at its slots and head dim) and the **scratch partial-slot count** (the widest of the capacity term and the per-row floor). Walks: the ring/capacity split, the byte sum over one and six layers with the global layer's capacity term isolated, and the slot floor. The `Cache` and `Scratch` records (Metal buffers, residency follows, taps) ride the Metal device tranche. Gate: gemma4 36/0, workspace 1845/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-sixtieth tranche of the synced census -- the Gemma 4 patch conversion)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/gemma4/image.zig:54-117` (`patches`, the decoder-free part of `For`) | ~15 | `crates/gemma4/src/image.rs` (extended) | The decoded **`Rgb`** record and **`patches`**: patches_merge's order (patch, then row, column, channel), RGB, the byte scaled by 1/255 in f64 then cast once to f32. A walk pins both a one-pixel and a two-pixel patch over a 2x2 image. The `prepare` step (decoder, Pillow resize, identity hash) still waits on the ported picture decoder. Gate: gemma4 37/0, workspace 1846/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-sixty-first tranche of the synced census -- the DFlash2 plan and ABI records)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/inkling2/dflash2_plan.zig` (the plan/ABI half) | ~180 | `crates/inkling2/src/dflash2_plan.rs` | The five constants, **`logitsVocab`**, the two slot byte offsets, the six kernel argument records (**`BlkDesc`**, the three batch args, the two top-k args) with their sizes and offsets asserted at compile time, **`blkDesc`** (the ring bounds with and without the from clamp), **`topkShards`**, **`q8Eligible`**, **`Q8Plan`** with its threadgroup and lane-check bytes, **`q8LinearPlan`**, **`q8HeadPlan`** and **`selectBits`**. Five upstream walks are mirrored (the block descriptor, the shards, the Q8 schedules, the sizing/offsets, the bit selector). The sharded bitonic top-k and the 4-bit quantizer/packer follow. Gate: inkling2 10/0, workspace 1851/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-sixty-second tranche of the synced census -- the DFlash2 top-k and quantizer)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/inkling2/dflash2_plan.zig` (the compute half) | ~250 | `crates/inkling2/src/dflash2_plan.rs` (extended) | The bf16 value/round pair and MLX's half-to-even `rint`, the **4-bit g64 quantizer** (min/max range, sign of the larger edge, scale/bias refinement, low-nibble-first packing) and the **tiled packer** (32-row tiles, tail padding, `[ng][32][8]` word order and interleaved metadata), plus the bitonic sort/merge and the **sharded top-32** (per-shard eight simdgroups, merge tree, optional id map, shard merge). The three upstream walks are mirrored -- the sharded top-32 against an exact sort across sizes/ties/maps/NaNs, the quantizer's exact zero/constant groups and bounded mixed/one-signed ones, and the packed tiles against the matmul reference. **With this `dflash2_plan.zig` is whole.** Gate: inkling2 13/0, workspace 1854/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-sixty-third tranche of the synced census -- the Inkling 2 attention reference)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/inkling2/attn.zig` | 324 | `crates/inkling2/src/attn.rs` | The host attention both ways: the limits, the **`Shape`** and **`Inputs`** records, the **shape gate** (grouped heads, head and bias-state widths, rows, the key bound by window or position, every array's length), the first-key window rule and the scale. The **float64 formula** (per head: the scaled dot, the distance bias, the sink in the max and the softmax, the gated value sum) and the **fp32 eager model** (the 32-lane mul-add chains, the xor-tree warp sums, the 128-thread block sum and the bf16 rounding points) are separate entry points over the same checks. All eight upstream walks are mirrored: one key with a sink, the bias under `rext`, the window, grouped heads, NaN/inf values, a +inf sink, a -inf sink, and the shape gate's per-condition refusals. Gate: inkling2 21/0, workspace 1862/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-sixty-fourth tranche of the synced census -- the CUDA TFQ5 launch arguments)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `cuda/tfq5.zig` (the launch argument packing) | ~80 | `crates/cuda/src/tfq5.rs` (extended) | **`decode_args`** (the fifteen words: the tensor addresses, input/output/partials, n/k, the two strides, Split-K and the two flags), **`decode_mixed_args`** (the dense set plus the row-block tables), **`reduce_args`** (the seven), **`fwht_args`** (the six) and **`prefill_args`** (the twelve, with the fp8 LUT only for fp8). A walk reads every packed slot back through `launch::Args::integer`, pinning the kernels' argument order. The actual `launch` calls and the MoE argument builders remain the device seam. Gate: cuda 39/0, workspace 1863/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-sixty-fifth tranche of the synced census -- the Inkling 2 kept prompt state)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/inkling2/kept_state.zig` | 185 | `crates/inkling2/src/kept_state.rs` | A kept prompt state's attention rows for any backend: the **`Visit`** record (head-major K/V, heads, ring, row, global), the **kept-rows rule** (all rows on a global layer, the window less one on a sliding one), the **packed byte count** and the **fit check**, and the **`Piece`/`Walk`** iterator yielding one contiguous copy per visit, side (K then V), head and position, splitting a head where its ring wraps. All three upstream walks are mirrored: a state restored into caches of other capacities and checked row by row, the exact pieces of a wrapped head, and mixed visit geometries preserving every packed byte for every window and position. Gate: inkling2 24/0, workspace 1866/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-sixty-sixth tranche of the synced census -- the Inkling 2 drafter sidecar detection)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/inkling2/drafter_sidecar.zig` | 116 | `crates/inkling2/src/drafter_sidecar.rs` | Bundled DFlash2 sidecar auto-detection: the two subdirectories in priority order, the `TF_INK_AUTO_DRAFTER` switch (default on), **`isBundledDFlash2`** (a bounded `config.json` read whose `dflash_config` must be an object, plus `model.safetensors`), **`detect`** (drafter before dflash2), the **`Resolved`** record and **`resolveWith`** (explicit path, `none`, the drafter name, drafts off, auto off) with **`resolve`** at the environment. Upstream's walk is mirrored over a temp directory: plain packs, a config without weights, priority when both exist, every override, and a non-DFlash2 config ignored. The crate gained `serde_json` for the config document. Gate: inkling2 25/0, workspace 1867/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-sixty-seventh tranche of the synced census -- the DFlash2 tree sampling and calibration)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/inkling2/dflash2_tree.zig` (the sampling/calibration half) | ~150 | `crates/inkling2/src/dflash2_tree.rs` | The environment controls with typed readers, the shared-budget resolution (off, default, capped at the width), the keyed Gumbel race draws (**SplitMix64** matching the core lane draw, the position key base, the 24-bit uniform just below one, the Gumbel noise), the **`GumbelCtx`** record and the online logistic **`Calib`** (slope clamped at init, `estProb`, the bounded `observe` step, and `observeRound` skipping unreachable parents). Upstream's calibration walk is mirrored exactly, plus the budget resolution and the key determinism/range. The ABI records and the anchored/best-first tree builders (with the coupled re-exports) follow. Gate: inkling2 28/0, workspace 1870/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-sixty-eighth tranche of the synced census -- the DFlash2 tree builders and ABI records)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/inkling2/dflash2_tree.zig` (the ABI records and tree builders) | ~400 | `crates/inkling2/src/dflash2_tree.rs` (extended) | The eleven kernel argument records (**`EdgesSlot`/`EdgesArgs`**, **`TreeSeg`**, the four prep/attention records, the three conv records, **`CommitTreeHistoriesArgs`/`CommitTreeKvArgs`**) with every size and offset asserted, **`DeferredTreeCommit`**, **`BuiltTree`** and **`HeapEntry`**, the max-heap (`heapBetter`/push/pop), **`expandParent`** (deduplicated tokens, the left budget, the score bound), **`buildAnchoredTree`** (the confidence-floored spine, then best-first siblings and the tip) and **`buildTree`** (purely best-first). Upstream's fourth and fifth walks are mirrored (a peaked lattice is chain-like while an uncertain one branches to the exact budget; the anchored tree never accepts fewer tokens than the floored chain, over 256 random targets), with the ABI asserts at compile time. The coupled re-exports follow with `dflash2_tree_coupled.zig`. Gate: inkling2 30/0, workspace 1872/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-sixty-ninth tranche of the synced census -- the DFlash2 coupled tree and metadata)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/inkling2/dflash2_tree_coupled.zig` | 422 | `crates/inkling2/src/dflash2_tree_coupled.rs`, `crates/inkling2/src/dflash2_tree.rs` (the re-exports) | The Gumbel-coupled half: **`coupledRowProbs`** (deduplicated positive candidates, the z-order, top-k, top-p with the coupled slack, the min-log cut, then the keyed Gumbel posterior or the capped raw probability), **`coupledUnaryConf`** (the softcap, the same truncation and the keyed noise), the private **`expandParentCoupled`**, **`buildCoupledTree`** (the fixed budget with the branch floor), and the target-verify metadata -- **`TreeMeta`/`toSeg`**, **`linearMeta`**, **`buildMeta`** (the depth, ancestor mask/rows and conv taps from the parents), **`validatePath`**, **`isLinearPrefix`** and **`commitConvIndices`**. dflash2_tree now re-exports the coupled surface as upstream does. Walks: the posterior collapsing to the softmax with coupling off and the capped single candidate, the unary share with the softcap, the metadata from a linear and a branching parent list with the refusals, and the path/conv rows. Upstream's two serial conv/attention walks ride the conv/attention geometry tranche. Gate: inkling2 34/0, workspace 1876/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-seventieth tranche of the synced census -- the DFlash2 serial geometry walks)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/inkling2/dflash2_tree_test.zig` (the serial conv and attention walks) | ~200 | `crates/inkling2/src/dflash2_tree_coupled.rs` (tests) | The ancestor-tap static conv against a serial reference for every root-to-node path of a ten-row branching tree, with the committed history rows checked through `commitConvIndices`; and the GQA tree attention (the ancestor mask with ring wrap) against the scalar online-softmax reference for every node in both the sliding and global configurations, plus the in-place KV compaction along a non-contiguous path. The serial helpers are the file's own (the port's SplitMix64-free deterministic fills). **All eight upstream walks of `dflash2_tree_test.zig` are now mirrored.** No production code changed. Gate: inkling2 36/0, workspace 1878/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-seventy-first tranche of the synced census -- the GLM draft-source chooser)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/glm/metal_dflash_source.zig` | 356 | `crates/glm/src/metal_dflash_source.rs` | Which draft source a GLM stream's next round uses, by measured tokens a millisecond: the **`Source`** pair, the **`Rule`** constants (production and the shared-window variant), the **`Yield`** ring of the latest 16 rounds with per-round, ms-per-round and per-ms averages, the **`Chooser`** state machine (observe, the drafter's keep test, probe start, a non-mutating peek, settled-on-MTP, and the next-round decision with its periodic probes), and the **`Shared`** multi-stream tracker (one chooser a stream count, prefill-safe timing that ignores incomplete rounds, the sampled MTP lock and the reset). All ten upstream walks are mirrored: chat-like and code-like streams, prefill timing, poor starts and returns, head/Dflash yield flips, no-draft capability, the shared chooser, the yield average and the shared rule's margin. Gate: glm 60/0, workspace 1888/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-seventy-second tranche of the synced census -- the DeepSeek-V4.1 row table)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/deepseek_v41/rowtab.zig` | 206 | `crates/deepseekv41/src/rowtab.rs` | Row mode's per-row metadata: the bucket ladder and its rounding within a cap, the **`Seg`** window record, the six-column **`Col`** table, the **mix check** (window rows, unique slot, limit and slot range), **`bounds`/`totalRows`/`lastPos`**, the **`plan`** that writes each window's position, rslot/wslot, carry-aware prev and src into the padded table (padding mirrors the last real row and writes nothing) plus the int32 rslot copy, the **table layout** (`tableBytes`, `colOffset`, `rslot32Offset`) and the **forward packing** that keeps segments whole under a row cap. All five upstream walks are mirrored (buckets, the Python-reference plan, the checks, the packing, the layout). Gate: deepseekv41 15/0, workspace 1893/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-seventy-third tranche of the synced census -- the HY4 kept-image layout)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/hy4_flash/serve_snapshot_layout.zig` | 218 | `crates/hy4flash/src/serve_snapshot_layout.rs` | The kept-state disk image's host metadata and byte layout: the widths, the magic and version, the **`Spec`** and the 88-byte **`Header`** with its field-order codec (validated against the `extern struct` size), the **`Layout`** (aligned metadata, KV rows, index tokens, complete groups, sparse layers), **`encodeHeader`** (unheld draft slots zeroed), and the **decode validators** (magic/version/flags/geometry/position, total size, metadata sizes, held tail) with the history and logits accessors. Both upstream walks are mirrored: the layout and independent serialization, and truncation/stale-geometry/incomplete-metadata refusals. Gate: hy4flash 7/0, workspace 1895/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-seventy-fourth tranche of the synced census -- the Qwen3.5 staged references)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/stages.zig` | 346 | `crates/qwen35/src/stages.rs` | The staged forward reference: the **`Point`** plane model (embed, per-layer mixer/block, final, logits) with its file names and the **`count`/`point` inverses**, the **`admit`** conditions (one stream, a chain, a head), the **`isChain`** check and the **`DeviceHook`** trait. The **`Round`** holds one buffer's planes: the two capacities, plane offsets, marks (duplicate and over-capacity refused) and the all-or-nothing **`end`** that hands views to the recorder and spends its marks either way. The **`Recorder`** keeps each plane's rows, the positions and the logit positions, validates a round whole before appending, and writes the stage files with `index.json`. Upstream walks 1, 2 and 4 are mirrored; walk 3 (the allocation-failure enumeration) is not reproducible in Rust without an injectable failing allocator, recorded. Gate: qwen35 46/0, workspace 1898/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-seventy-fifth tranche of the synced census -- the Qwen3.5 TP shard spans)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/qwen3_5/cuda_shard.zig` | 239 | `crates/qwen35/src/cuda_shard.rs` | A TP rank's share of the dense hybrids: the 128-element tile, the attention and linear head widths and the rank bound; the **`Span`** and **`Shape`** records; and **`Share::of`** -- the even head split, the KV head rule (whole heads, or one head kept by its query ranks when heads are fewer than ranks), the 128-tile split that refuses rather than rounds, and the q/o/qkv (three offset segments)/z/heads/out/mlp/vocab/hidden spans, with the conv spans equal to qkv's. All seven upstream walks are mirrored: TP 2 and 1, TP 4/8 with the head split and tile refusal, off-tile widths, bad ranks and unsplittable heads, the head-keeping invariants, and the hidden tiling. Gate: qwen35 53/0, workspace 1905/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-seventy-sixth tranche of the synced census -- the FlashNext draft-depth cost)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/drafts_cost.zig` | 193 | `crates/flashnext/src/drafts_cost.rs` | Draft depth by cost: the per-depth landing rates with their online update toward kept drafts, the measured round times with their moving average and the interpolation/extrapolation (a slope past the widest, a row's share with one width), the expected-tokens-a-ms best, the head round picker (unmeasured depths first, then the best with one-deeper/one-shallower probes), the copied-window drafts, and the SSD depth selector (an unmeasured depth first, then the least time a token with a periodic probe around it) over its depth table. All six upstream walks are mirrored. Gate: flashnext 203/0, workspace 1911/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-seventy-seventh tranche of the synced census -- the DeepSeek-V4.1 draft cost table)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/deepseek_v41/draft/costs.zig` | 177 | `crates/deepseekv41/src/draft_costs.rs` | The verify/DSpark cost table: the row and slot bounds and the wide buckets, the **`Costs`** record (the plausibility rule, the clamped window lookup, the past-the-table line, microsecond encode/decode), the JSON calibration cache parse, Python's half-to-even rounding, the unmeasured default model and the calibrated table (monotone pooling of adjacent violators, linear extension past the measurements, non-decreasing). Both upstream walks are mirrored plus a JSON round-trip/refusal walk. Gate: deepseekv41 18/0, workspace 1914/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-seventy-eighth tranche of the synced census -- the DeepSeek-V4.1 round profiler)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/deepseek_v41/metal/round_prof.zig` | 412 | `crates/deepseekv41/src/round_prof.rs` | A decode round's host phases, GPU time and drafter passes summed by launch shape: the **`Phase`/`Event`** enums with their names, the **`Series`** (count, sum, the kept samples and nearest-rank percentiles), the **`Round`** being timed (laps, skips, books, command-buffer spans, and `end` writing the round's wall time, its residue and the next round's seam), the **`RoundProf`** (one group per slots/row-bucket/drafted shape, the command-buffer and drafter series, periodic summaries with their reset) and the text summary. Six of upstream's seven walks are mirrored; the allocation-failure walk has no Rust equivalent without an injectable failing allocator, recorded. Gate: deepseekv41 24/0, workspace 1920/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-seventy-ninth tranche of the synced census -- the FlashNext host page warmer)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/flashnext/host_pages.zig` | 230 | `crates/flashnext/src/host_pages.rs` | The gather's page warmer: the populate-read constant, the page size (16 KiB on Apple Silicon, 4 KiB elsewhere), the injectable **`Advise`** hook (the kernel `madvise` is the platform seam), the **`Region`** record and the page cap. **`Warmer::init`/`initWith`** align every span to pages and give each region its first bit; the atomic bit table; **`warm`** coalesces each run of unseen pages into one advice call (or asks for everything untracked); **`cold`**; and **`ask`**, which sets the bits then tries populate-read, falling back to will-need for good only on EINVAL. All four upstream walks are mirrored: pages asked once with the bytes unchanged, the EINVAL-versus-other-error fallback, the off-region range, and the over-cap set. Gate: flashnext 207/0, workspace 1924/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-eightieth tranche of the synced census -- the MOSS image crate and denoising schedule)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/moss_image/schedule.zig` | 194 | `crates/moss_image/src/schedule.rs` (a new crate) | The denoising schedule from `scheduler_config.json`: the **`Config`** parse with the class check and every turned-on option refused, the f32 **torch linspace** (fused from the start below halfway and from the end after), the shifted **grid**, the **`Schedule`** record, **`past`**, and **`set_timesteps`** (the grid snapped to the nearest reversed training level, repeats dropped, timesteps scaled, sigmas one longer ending at 0). All three upstream walks are mirrored -- the released config and refusals, the 100+ recorded cases checked by SHA-256 of the f32 bytes over the upstream `schedule_torch.json` fixture, and the longer-request loop -- the first test file with a digest oracle rather than a hand value. The crate joins the workspace. Gate: moss_image 3/0, workspace 1927/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-eighty-first tranche of the synced census -- the MOSS image transformer config)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/moss_image/config.zig` | 94 | `crates/moss_image/src/config.rs` | The released geometry (hidden, heads and head width, FFN, layers, text blocks, context, time dim, channels, the fixed norm eps, rotary bands and base, the prompt bound, the 16-pixel latent row) and the two checks: **`grid`** -- the aligned latent grid of an image, refused for a zero/unaligned side and for anything past the device's uint row bound in the MLP's widest buffer -- and **`check`** -- the transformer config's class, seven sizes and rotary base, each refused by name. Both upstream walks are mirrored: the released config passing with another depth/base/class refused, and the aligned huge dimensions refused without overflowing. Gate: moss_image 5/0, workspace 1929/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-eighty-second tranche of the synced census -- the MOSS image seeded latents)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/moss_image/noise.zig` | 185 | `crates/moss_image/src/noise.rs` | The pipeline's starting latents as torch's x86 AVX2 path makes them: the **MT19937** engine with its tempering and 24-bit uniform, the **AVX `log256_ps` and `sincos256_ps`** transcribed lane by lane (every fused multiply-add, mask, bit flip and +0 add kept), the 16-wide **Box-Muller fill**, the chained **`draw`** (a whole buffer, then 16-wide chunks, the tail refilled from the generator), **`randn`**, and the channel-major **`latents`** transpose. All three upstream walks are mirrored -- the 2 pi bits, the MT19937 reference output and the 60+ recorded cases checked by **SHA-256 of the f32 bytes** against `torch.randn` over the upstream `noise_torch.json` fixture (copied byte-identical). The polynomial coefficients carry an explicit clippy expect: they are the AVX source's exact f32 values. Gate: moss_image 8/0, workspace 1932/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-eighty-third tranche of the synced census -- the MOSS image host modulation)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/moss_image/host.zig` | 212 | `crates/moss_image/src/host.rs` | The host's part of a pass: the bf16 **bits/widen/round** (reusing the ported core rounding), the 8-bit **picture rule** and its ties-to-even, the **rotary tables** (the image rows centred at the prompt's frame, then the prompt rows along the frame axis), the bf16 **projection** (fp32 sums, one rounding after the bias), and the shared **modulation** vectors -- the sinusoidal time embedding, two time projections with SiLU, the blocks' shift/scale/gate pairs and the head's shift/scale (scales stored as `1 + scale`), plus the ones vector. All five upstream walks are mirrored: the bf16 ties and NaN, the rotary positions, the projection's rounding order, the exhaustive old-spelling comparison over every zero/subnormal/infinity/NaN/tie and a random stream (the port's generator replacing Zig's), and the picture rule. Gate: moss_image 13/0, workspace 1937/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-eighty-fourth tranche of the synced census -- the MOSS image reference gates)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/moss_image/reference.zig` | 169 | `crates/moss_image/src/reference.rs` | A run's rows against exact ones, gated by the reference's own distance: the **`Match`** measures (largest absolute difference, cosine, the worst row's relative L2 and its index) over a generic sample pair, the **bf16-rounding reference** (the closest a bf16 result can be), the **`FACTOR`**, the **`Verdict`** with **`gate`**/`within` (cosine error and worst row each within the factor), **`wider`** (two reference runs as their spread) and **`accept`** (every gate plus an identical repeat). All five upstream walks are mirrored: a close result passing, a planted row mismatch failing while repeated, a different repeat failing, a float64 row outside the reference, and the spread gate, with the synthetic rows over the port's generator. Gate: moss_image 18/0, workspace 1942/0, strict all-target clippy clean. |

## Ported (Phase 3, six-hundred-eighty-fifth tranche of the synced census -- the MOSS image generate options)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/moss_image/generate.zig` | 452 | `crates/moss_image/src/generate.rs` | tf-moss-image-generate's options: the usage text, the option and error enums, the token scan -- skip-layer guidance refused under every spelling, `--` options taking the next token (an option-looking value refused and named, the guidance case distinguished), the output path taken once -- the finished width/height pair checked once so a later `--width` rescues an earlier side, the required prompt and output, the trimmed prompt byte cap, and the refusal sentences with each option's bound. All sixteen upstream walks are mirrored. Gate: moss_image 34/0. |

## Fixed (Phase 3, three load-sensitive walks)

| Upstream | Rust | Notes |
|---|---|---|
| `fabric/stage_net.zig:194`'s test, `stage_inbox`'s bound test, `core/keepalive.zig`'s window test | `crates/fabric/src/{stage_net,stage_inbox}.rs`, `crates/core/src/keepalive.rs` | The no-listener connect retries until a just-released port stays free; the inbox waits on the posted handles instead of a snapshot of the queue the worker drains; the monotonic clock gets a fixed epoch so literal instants compare as against upstream's absolute clock (ADR-043). All three now pass repeatedly in isolation, and the workspace is 1958/0. |

## Ported (Phase 3, six-hundred-eighty-sixth tranche of the synced census -- the MOSS image prompt encoder config)

| Upstream Zig | Lines | Rust | Notes |
|---|---|---|---|
| `families/moss_image/encoder_config.zig` | 115 | `crates/moss_image/src/encoder_config.rs` | The prompt encoder's geometry (Qwen3.5's text model: hidden, layers, vocab, FFN, the full-attention interval, heads and KV heads, head dim, rotary, theta, the DeltaNet key/value widths, conv taps, the mixed row, eps, the prompt bound) and its config check: the model kind, thirteen integer sizes, the two boolean flags, the norm eps, the partial rotary factor, the rope theta and the per-layer attention types against the interval, each refused by name. Upstream's walk is mirrored: the released config passing, and a changed width, theta, swapped layer types or another model kind refused. Gate: moss_image 35/0, workspace 1959/0, strict all-target clippy clean. |
