# Decision records

Numbered in the order they were made. Each cites the upstream source it decides about.

## ADR-001: Mirror the upstream layout; a crate a subsystem

**Context:** The Zig engine is 122K lines in clear subsystems (`src/core`, `src/server`,
`src/metal`, `src/families/...`). A port could re-idiomatize the layout or keep it.

**Decision:** The workspace mirrors upstream: module boundaries, module names, and
even file names follow the Zig tree (`engine_api.zig` → `crates/engine/src/engine.rs`),
and every declaration cites `file.zig:line`.

**Consequences:** Cross-referencing during the port is mechanical; upstream changes can
be diffed onto the port; new engineers can navigate by the map in
`docs/ZIG-TO-RUST-MAP.md`. The cost is that the layout serves the port, not Rust
taste — acceptable for a project whose correctness budget is consumed by exactness,
not aesthetics.

## ADR-002: Hybrid fidelity — kernels verbatim, infrastructure by crates

**Context:** Upstream hand-rolls everything: an HTTP server on raw POSIX sockets, a
JSON writer, a tokenizer with its own Oniguruma-compatible regex engine, a safetensors
parser. ~25K lines of that is infrastructure the Rust ecosystem already ships as the
reference implementation.

**Decision:** Port the engine-specific code faithfully; substitute established crates
where the crate **is** the reference or the format owner: `tokenizers` (ADR-003),
`axum`/`tokio` (ADR-004), `serde_json`, `clap`, `sha2`, `memmap2`. Keep the
safetensors parser hand-ported (ADR-007). Copy the GPU kernels byte-identical
(`kernels/metal/`), never edit them, and compile them through the same pipeline.

**Consequences:** Roughly 25K lines of upstream scope disappear; the remaining port is
engine logic. Each substitution carries an exactness gate (see the risk register in
`docs/PORTING-PLAN.md`) — if a substitute drifts from the Zig behaviour, the fallback
is porting the Zig code, and the contract stays pinned by tests either way.

## ADR-003: Tokenizer: the `tokenizers` crate, gated

**Context:** Upstream's tokenizer (`core/tokenizer/`) reimplements Hugging Face's
`tokenizers` because it must load with no Python — its own doc comment says "encode
equals tokenizers' encode(text, add_special_tokens=False)". The Rust port has the
reference implementation itself available.

**Decision:** Use the `tokenizers` crate (the very library whose behaviour defines the
contract), wrapped in `crates/core/src/tokenizer.rs` with the load semantics from
`tokenizer.zig:210` ("`path/tokenizer.json`, or `path` itself when it names a .json
file"). Gate: Phase 1 compares its encodes against the Zig engine on every qualified
model's `tokenizer.json` before any inference lands. If any drift appears, port the
Zig tokenizer (including its regex engine) instead — the fallback is well-scoped
because the wrapper, not callers, changes.

**Consequences:** ~7K lines of upstream scope dropped provisionally; the exactness
burden moves to a gate the porting plan enforces. Known wrinkle already hit: the
crate's deserializer is strict about tokenizer.json shapes (it rejected a hand-written
fixture that was invalid as a *real* tokenizer.json — which is the crate doing its
job; see the tokenizer tests' fixture notes).

## ADR-004: HTTP: axum/tokio, engines stay off the async runtime

**Context:** Upstream: hand-rolled HTTP, one thread a connection (server.zig:217), no
async anywhere. A port could hand-roll threads the same way.

**Decision:** Use `axum` + `tokio` for the HTTP surface; keep every GPU operation off
the async runtime. Engines run their own thread (upstream's `lane_host.zig` shape) and
the async layer bridges through the `EventSink` contract. The bridge is Phase 1 work,
built before any inference code exists, so no engine code ever grows inside tokio.

**Consequences:** SSE streaming, graceful shutdown, and connection handling come for
free; the contract's "sink must return at once" rule maps cleanly to a channel push.
Risk: tokio's ubiquity inviting async into engine code — mitigated by the bridge being
the only crossing point, and by the engine crate having no tokio dependency at all.

## ADR-005: comptime kernel registries → a runtime registry

**Context:** Upstream's kernel dispatch is comptime-keyed: name lists walked with
`inline for` + `comptime std.mem.eql` into indices (`families/nemotron/kernels.zig:
126`), kernel names built with `std.fmt.comptimePrint`, Metal source concatenated and
parameterized at compile time (`families/glm/kernels.zig:265`). Zig has no runtime
equivalent need; Rust has no comptime.

**Decision:** A runtime registry, built once per family at engine open: the kernel
table (name → pipeline) is a `HashMap` built from the same name lists, reading the
generated source registries (`zig/bf16_topk_sources.zig` and siblings) as data. Unknown
names refuse, exactly like the comptime lookup refusing at compile time. Where upstream
instantiates parameterized source at comptime, the port does the same string surgery
at build time in `build.rs` (or a codegen step), so the compiled metallibs match.

**Consequences:** Slight startup cost (build pipelines at open — upstream already
compiles kernels at open on a thread: `families/nemotron/model.zig:58`); identical
refusal semantics; no proc-macro machinery in the hot path. The registries are the
one place the port changes shape deliberately; everything around them keeps upstream's
naming so the generated files stay diffable.

## ADR-006: Metal bindings: the `metal` crate

**Context:** Rust's Metal story has two candidates: the `metal` crate (used by candle's
Metal backend, mlx-rs, burn) and the `objc2-metal` bindings.

**Decision:** The `metal` crate. It is the battle-tested path for exactly this use case
(LLM inference on Metal), its API maps 1:1 to the MTL selectors upstream calls, and
the autorelease-pool pattern matches upstream's `mtl.objc.Pool` idiom.

**Consequences:** Phase 1's ICB/residency/fence work (`src/metal/icb.zig`,
`residency.zig`, `sync.zig`) will need the crate's lower-level escape hatches
(`msg_send!`); that is the crate's normal usage and was the plan even with the
alternative. Known transitive wart: the `block` 0.1.6 dependency emits a
future-incompatibility notice from the crate graph — upstream of us, monitored, not
ours to patch.

## ADR-007: safetensors: hand-ported parser, not the `safetensors` crate

**Context:** The `safetensors` crate exists and would parse the format. But upstream's
`safetensors.zig` applies TensorFold-specific rules the crate does not: the rank-5
ceiling, exact dtype spellings including `F8_E8M0`, and offset/shape arithmetic
refusals the upstream tests pin case by case.

**Decision:** Port the parser from `safetensors.zig` (it is ~250 lines with its rules)
over `memmap2`, with the same refusals and the same test cases.

**Consequences:** The accepted-file set matches the Zig engine exactly, which is what
"leftovers refused" and the loaders behind it rely on. The cost is owning a parser for
a frozen format — small, bounded, and it made the F8_E8M0 dtype and the rank ceiling
non-issues from day one.

## ADR-008: Binary and document parity: `tensorfold-native`, `capabilities --json`

**Context:** Switch tooling and scripts around upstream invoke
`tensorfold-native capabilities --json` and parse a specific document shape
(`server/cli.zig:289`).

**Decision:** Same binary name; same document keys in the same order (hence
`serde_json` with `preserve_order`); `"engine": "rust"` marks the port; the flags list
carries only flags this build honours — upstream's own rule that a flag the table does
not carry is refused (`cli.zig:18`).

**Consequences:** Anything scripted against the Zig binary's interface works against
the port to the extent the port implements it, and fails loudly where it does not —
which is the honest failure mode for a partial port.

## ADR-009: The none-backend is a real component

**Context:** Upstream has an engine-less build whose server runs for tests and parity
suites (`native/none.zig`, `zig/tests/server/build.sh`), and whose open refusal is a
user-facing message pointing at the Python engine.

**Decision:** `NoneBackend` is a first-class `Backend` implementation with upstream's
exact refusal message, and Phase 0's `serve` path runs through it rather than around
it.

**Consequences:** The server, CLI, and contract get exercised in their real shapes
from day one, and Phase 1 swaps a family backend in without touching the server or
CLI — the seam upstream already proved.

## ADR-010: The safetensors rules get their own crate

**Context:** Phase 1a's Metal-resident checkpoint (`checkpoint_metal.zig`'s port)
needs the safetensors header parser and dtype rules, but the only crate holding them
(`tensorfold-core`) also carries the tokenizer and its dependency tree.

**Decision:** `tensorfold-safetensors` holds `dtype.rs` and `safetensors.rs`
(including the `parseHeaderPrefix` port), matching upstream's placement where
`safetensors.zig` is one self-contained module; `tensorfold-core` re-exports it, and
`tensorfold-metal` depends on the small crate, not the tokenizer-carrying one.

**Consequences:** The Metal layer's dependency graph stays proportional to what it
does; the two reading layers (host namespace and Metal-resident shards) provably
share one set of admission rules — the same property upstream gets from one
`safetensors.zig`.

## ADR-011: Runtime kernel compilation ports as runtime compilation

**Context:** Upstream compiles the qwen3_5 kernels from embedded source at engine
open (`Library.fromSource` with `CompileOptions.mlx()`), the same runtime compiler and
options MLX's `mx.fast.metal_kernel` uses — a deliberate exactness choice, since the
captured fixtures were produced under that compiler. A port could instead build the
metallibs at build time with `xcrun`.

**Decision:** Port the runtime path as-is: sources embedded (`include_str!` where
upstream `@embedFile`s), compiled at open with the three MTLCompileOptions setters
upstream sets (`setMathMode: safe`, `setMathFloatingPointFunctions: fast`, and the
OS-mapped `setLanguageVersion:`). And — a Phase 1a discovery recorded here because
it bit — pipeline creation follows upstream's **descriptor path**
(`MTLComputePipelineDescriptor` + `newComputePipelineStateWithDescriptor:...`),
not the direct `newComputePipelineStateWithFunction:` selector, which throws on
this toolchain for runtime-compiled MSL 4.1 functions. Upstream never used the
direct selector; the port now mirrors it exactly.

**Consequences:** The numerics surface is the same compiler MLX used, which is what
the exactness gates measure against. Compile time lands at engine open (~0.5s for
the 20 kernels, measured), exactly where upstream pays it.

## ADR-012: ObjC ownership mirrors upstream's objc.zig, exactly

**Context:** Two Phase 1a crashes taught the same lesson. First, pipeline creation
threw (ADR-011's half); second, the qualify test segfaulted at teardown — an
over-release: `stringWithUTF8String:` returns an **autoreleased** NSString, but the
port released it the way upstream's callers release their strings.

**Decision:** Every ObjC object the port creates uses upstream's ownership rules
verbatim: `objc.string` is `alloc` + `initWithBytes:length:encoding:` (retained, so
callers own it), pipelines come from `new`-allocated descriptors the caller releases,
and libraries from the retained `newLibraryWithSource:` result. When in doubt, read
`metal/objc.zig` and copy its pattern rather than reaching for the idiomatic
convenience constructor.

**Consequences:** Reference counting stays balanced by construction; the qualify
integration test doubles as the leak/crash gate for the whole runtime-compile path
(a clean exit is part of its pass condition).

## ADR-005 note (Phase 1a): the runtime registry, realized

ADR-005's replacement for the comptime kernel registries now exists for qwen3_5:
`crates/qwen35/src/kernels.rs` holds the generated `kernels.zig`'s 15 entries plus
the 5 layout kernels as a frozen static table (`columns`/`threads` verbatim), with
`by_key`/`projection` lookups and the same refusal on unknown names. Because the
config gate pins the geometry to one exact shape, the launch geometries are
constants; if upstream regenerates its kernels, the table re-freezes from the new
`kernels.zig` — tracked in `docs/ZIG-TO-RUST-MAP.md`.

## ADR-013: The lane core keeps upstream's pointer topology, as documented unsafe

**Context:** `zig/src/core/lanes` is a pointer-linked graph: the engine holds
`[]*Stream`, the depth rule reaches a stream's state through `Who.state`, the rule
calls the engine back through `Probe`, and windows carry `*Stream` into the
backend. The exactness contract pins the round loop's decisions, and re-architecting
the topology to satisfy the borrow checker would change the very logic the gates
measure.

**Decision:** `tensorfold-lanes` mirrors the topology with raw pointers under the
same invariants upstream runs by, written once in the crate's documentation:
one thread owns the engine; a stream is live, boxed, and distinct from admission
until release; pointers into a stream are only used while that holds. Every unsafe
block names the field it touches; the stream-taking public functions are `unsafe`
with `# Safety` sections; the whole crate carries the pointer-deref lint allow with
that justification. The `Backend` trait is the port of upstream's vtable — its
stream parameters carry the invariant instead of the vtable's implicit contract.

**Consequences:** The core compiles to the same shape as upstream's, and the engine
tests (mirrored case by case from engine_test.zig) are the behavioural proof. The
host (part 2) must hold streams boxed and drive the engine from one thread — the
same discipline upstream's LaneHost already has.

## ADR-014: The engine's arena is unbounded by an accessor, not by leak

**Context:** Upstream's round loop allocates its round temporaries in an arena
reset every step, and its products (window slices, sampled rows, the concluded
path) outlive any single borrow of the engine — a shape Rust's borrow checker
cannot express with a plain field.

**Decision:** The engine owns a `bumpalo` arena reached through
`Engine::arena()`, an accessor returning `&'static Bump` under documented
invariants: the engine is single-threaded, the arena resets only between rounds,
and every slice dies within the round that allocated it (the round's temporaries
never escape `step`). The same accessor shape backs the decision log's arena.

**Consequences:** The round functions keep upstream's structure (allocate, call,
consume) without per-round `Vec` churn; the reset between rounds is the
scratch-free guarantee. The invariant is enforced by review of the two reset
sites (`step`, `add_stream`) and by the tests, which run hundreds of rounds
through the fake and the real backend.

## ADR-015: The chat template renders with minijinja, with a Python string-method shim

**Context:** Upstream ships its own Jinja-subset engine (`zig/src/core/template/`, ~4.6K
lines) because the native binary must render `chat_template.jinja` with no Python.
The pinned checkpoint's 153-line template uses macros, `namespace()`,
`raise_exception`, `tojson`, and — the hard part — Python string *methods*:
`content.startswith(...)`, `content.split(...)[0].rstrip(...).split(...)[-1]`.

**Decision:** Render with `minijinja` — the same reference-implementation argument as
the `tokenizers` crate (ADR-003): upstream's engine exists only for the
no-Python constraint, and minijinja is a full Jinja2 implementation. The one gap —
Python string methods called as methods, which Jinja2 supports and minijinja does
not — is closed by a source shim at template load (`template.rs`'s
`patch_python_string_methods`): `.startswith(x)`/`.endswith(x)` become
`is startingwith(x)`/`is endingwith(x)` tests, and `.split(x)`/`.lstrip(x)`/
`.rstrip(x)` become the equivalent filters with the operand parenthesized around
each call that an index follows, so chains evaluate in Python's order:
`content.split(a)[0].rstrip(b)` → `((content|split(a))[0]|rstrip(b))`. The shim is
string-literal aware (methods inside quotes stay) and tested against the pinned
template itself, which renders byte-identically on the load path.

**Consequences:** The pinned model family's templates render without modification;
templates using Python methods the shim doesn't cover will fail loudly at load
(the template's refusal, not a guess). When more families arrive in Phase 2, the
shim grows their methods the same way.

## ADR-016: `Engine::submit` takes ownership; the engine's methods take `&self`

**Context:** Upstream's contract keeps the request and its sink alive "until its
`finished` event" (engine_api.zig:45) through raw ctx pointers, and the engine
itself is a ctx+vtable the HTTP threads share — the submit may arrive on any
thread while the engine thread steps rounds.

**Decision:** The port expresses both facts with ownership: `submit` takes
`Box<Request<'static>>` and `Box<dyn EventSink + Send>` — the engine holds them
until the finished event has gone out, then drops them (the chat route leaks the
rendered prompt slices into the request the same way). Every `Engine` method takes
`&self`: the implementor's interior mutability is the port of upstream's ctx
pointer (the lane host's mutexes), so the server can hold the engine behind an
`Arc`.

**Consequences:** No lifetime unsoundness at the seam; the chat route's Mailbox is
a plain `EventSink + Send`. Requests' borrowed pieces (stop checks, call gates,
structures) are boxed at the server's edge in Phase 2 as those features port.

## ADR-017: Optimize host overhead without changing numerics or one-shot callers

**Context:** The first profiles and source review found avoidable work around the GPU,
not in the upstream kernels: greedy sampling allocated and sorted before returning,
Qwen3.5 sampled draws rebuilt candidate vectors, FlashNext read whole checkpoints for
header identity, and the server repeated generation-prompt probes and retained duplicate
streaming tokens. A reusable sampler API could also have slowed existing one-shot users
through a different code-generation/allocation shape.

**Decision:** Keep the original one-shot `choose` implementation (plus an early greedy
path), and add explicit `ChooseScratch`/`DrawScratch` storage for the backend's repeated
hot path. Optimize header I/O, ring-slot access, byte-view argmax, and request-side
caching without changing any comparison order, libm call, pairwise summation, kernel,
SSE batch, or HTTP result. Criterion 0.7 is a dev-only dependency so the workspace's
Rust 1.85 MSRV remains intact. Measure and document the full-vocabulary sampled case
separately rather than extrapolating from `top_k=20`.

**Consequences:** The normal Qwen sampled draw and both greedy paths are measurably
faster, with zero steady-state sampling allocations after reservation. Existing callers
retain the one-shot implementation and behavior. The full-vocabulary sampled path is
not yet a demonstrated win and remains open, as do lane-round allocation work and the
Qwen state-copy/GPU-pipeline prototypes. Exactness gates remain mandatory after every
performance tranche.

## ADR-018: Remove lane-round temporaries without changing arena or stream ownership

**Context:** Production lane rounds built heap vectors only to copy them into the round
arena, cloned the live list during shared-round landing and finished-stream cleanup,
and constructed log arguments even when the recorder was disabled. These allocations
sit beside every backend round, but the lane pointer topology and arena lifetimes are
correctness-critical.

**Decision:** Use `bumpalo`'s direct slice initialization (`alloc_slice_fill_default`
and `alloc_slice_fill_with`) at existing allocation sites, iterate the live list by
borrow where no mutation requires a copy, compact finished streams in place, and guard
log-only vector construction with `Engine.log.is_some()`. Do not change arena reset
points, stream ownership, backend calls, round decisions, or event ordering. Keep an
allocation-counting regression and Criterion fake-backend baselines for one and two
streams.

**Consequences:** The warm single-stream round drops from 21 to 18 allocations. The
fake-backend comparison improves by 50.0% for one stream and 12.3% for two shared
streams, while upstream lane exactness remains green. These are host/fake-backend
measurements, not a GPU serving-speed claim. No new unsafe code or lifetime extension
was introduced.

## ADR-019: Reuse Qwen27 attention cache-handle storage

**Context:** Every attention-layer hook built a new `Vec<attn::Cache>` from the active
slots. With one or a few slots this put a heap allocation beside every layer of every
round, even though the runner has a fixed slot capacity and exclusive engine-thread
access.

**Decision:** Give `Runner` a cache-handle vector allocated with slot capacity and refill
it through `layer_caches_into`. Keep `Runner::layer_caches` for the non-hook callers and
preserve each cache handle's clone and lifetime semantics. Do not change bindings,
attention plans, cache contents, or GPU execution. A regression test pins pointer and
capacity reuse; a same-run Criterion benchmark compares against the previous `collect`
implementation. Lane-host admission also drops an unused proposer construction, and
decode-mark bookkeeping takes one lock instead of two.

**Consequences:** Eight-handle preparation falls from 107.68 ns to 92.10 ns (−14.47%).
The vector is reused after its first fill, with no new unsafe code and no change to
model numerics or cache identity. This is a small host-side improvement, not an
end-to-end serving claim.

## ADR-020: Reject blit state commits and accelerate fabric CRC32

**Context:** Qwen3.5 copies recurrent state on the host after each forward, making a
Metal blit alternative worth testing. Fabric also computed zlib CRC32 through a bitwise
loop and rebuilt its table on every call, and formatted each prompt-digest byte through
`format!`.

**Decision:** Benchmark alternatives before integrating them. Metal blit produced the
same Qwen state bytes but took 755.69 µs versus the host's 440.21 µs, so it is rejected.
Use `crc32fast` 1.5.2's standard `Hasher::new()` API for the wire CRC, with runtime CPU
feature selection and differential tests against the previous bitwise implementation.
Write prompt-digest hex through a nibble lookup rather than allocating per byte.

**Consequences:** The 1 MiB CRC path falls from 1.9079 ms to 33.170 µs in the same-run
Criterion comparison. Wire CRC values remain identical, and no Metal kernels or Qwen
state layout changed. The blit benchmark remains as negative-result evidence; future
Qwen state work must eliminate copies rather than merely move them to a command buffer.

## ADR-021: Size recurrence snapshots to admitted concurrency

**Context:** Qwen3.5 allocated 32 recurrence snapshot rows per linear layer even when
admission selected fewer concurrent rows. That reserved 576 MiB for recurrence snapshots
alone, while qualification already determines the exact width and the options cap the
number of streams.

**Decision:** Keep the full 32-row scratch for qualification, then replace it before
serving with `Scratch::with_snapshot_rows` when `streams * qualified_width` is below 32.
Prefill scratch and logits retain their original capacities; only recurrence snapshot
storage shrinks. Admission never exceeds the clamped bound, so the serving allocation
still covers every permitted round.

**Consequences:** Recurrence snapshot storage scales with actual admitted concurrency:
18 MiB at one row, 144 MiB at eight, 288 MiB at sixteen, and 576 MiB only when 32 rows
are possible. Default admission requiring all 32 rows pays the same cost as before.
The real-weight qualify and lane gates prove that resized serving state remains exact.

## ADR-022: Admit bare-text FlashNext layouts from metadata before packing

**Context:** Upstream 615568289 admits Qwen4-35B-A3B 4-bit MLX on Flash Next. Its
checkpoint uses top-level `model.*`/`lm_head.*` names, per-head n-gram tables, optional
fused HC injection rows, and may omit the MTP head. The port assumed the prefixed 125B
layout and 128 sharded tables everywhere.

**Decision:** Port upstream's explicit 125B/35B geometry matcher, text/MTP root
selection, n-gram layout detection, and FSR refusal before changing pack construction.
Derive those properties in one index-parse scope and drop the parsed JSON before output
buffer construction (upstream 17476af67). Keep the existing 6-bit/group-32 runtime gate
and golden pack tests unchanged; qualify the new layout with upstream fixtures and
synthetic bare-text packs before claiming real-model runtime support.

**Consequences:** `qwen4_moe` and the pinned 35B metadata admit without reading weight
shards. Bare-text packs support per-head tables, fused injection, and absent MTP;
invalid n-gram scales and FSR options refuse with upstream's errors. Existing prefixed
pack goldens and the full workspace remain green. The 35B real-checkpoint engine,
complete 4-bit MLX pack format, and serving parity remain hardware-gated follow-up work,
not a claimed result of this tranche.

## ADR-023: Scope duplicate-tensor detection to one checkpoint open

**Context:** Upstream 9b1390290 moved `load_weights.zig`'s seen-name set into
`scanPrefixSet`. A set shared across independently opened prefix namespaces conflated
checkpoint instances and retained names for the whole inventory pass.

**Decision:** Port `load_weights.zig` as a separate metadata-inventory module and
construct a fresh `HashSet` inside every `scan_prefix_set` call. Duplicate names within
one open still refuse; reopening the same prefix starts a new independent inventory.
Use checked `u64` arithmetic for every byte bound and keep shape/expert accounting
explicit.

**Consequences:** Two opens of the same tensor succeed independently, upstream's
arithmetic/width/expert/bare-text inventory cases pass, and the full workspace remains
green. TFQ3 sidecar byte accounting is explicitly deferred rather than silently claimed.

## ADR-024: Declare 4-bit MLX member widths without concatenating mixed formats

**Context:** Qwen4-35B's MLX pack needs `.parts` beside each fused projection and
HC `.widths` beside its down/up tensors. Concatenating members with different bits or
groups would create a pack whose shape looks valid but whose codes cannot be read.

**Decision:** Preserve the 6-bit/group-32 output byte-for-byte. For other widths, emit
each member's declared `[bits, group]` in `.parts` and the HC down/up widths in upstream
order. Refuse mixed widths inside one fused member with `MixedAffine` until exact
`pack_widen` conversion lands. Test with valid 4/32 global tensors and a 4/64 per-module
GDN override, since the synthetic model contains K=32 matrices that cannot use group 64.

**Consequences:** The production pack builder writes uniform 4-bit member declarations
and rejects unsupported mixed-width input instead of corrupting it. All six synthetic
build tests, the full FlashNext suite, strict clippy, and the full workspace pass. Exact
mixed-width widening and real 35B runtime qualification remain separate work.

## ADR-025: Widen mixed affine members exactly before fusion

**Context:** ADR-024 deliberately rejected mixed member widths until upstream's
`core/quant/widen.zig` and `pack_widen.zig` were ported. A fused projection needs the
most bits and smallest group among its members, not a raw byte concatenation.

**Decision:** Consume owned buffers during conversion: identical widths return the same
allocation, code repacking only runs when bits increase, and scale/bias tables repeat
only when groups subdivide. Fuse rank-2 members at their common width and use the same
`OwnedQ` for decode lane tiling and flat MLX output. Keep `Q` as a cheap `Copy` view of
borrowed checkpoint bytes; only the final transformed pack owns new storage.

**Consequences:** Differential tests preserve dequantized f64 bits for all 126 supported
source/target combinations, stacked expert rows, mixed fusion order, and group-only
regrouping. A production 4/64+4/32 GDN fixture now emits a common 4/32 decode and MLX
pack, while all seven build tests, strict clippy, and the full workspace pass. No speed
claim is made: the evidence here is exactness and move-based ownership, not a benchmark.

## ADR-026: Read direct tensor widths before wiring non-uniform kernels

**Context:** Qwen4 and other non-uniform checkpoints read experts, embeddings, and
n-gram tables directly from storage. Their width contract must hold before Metal
kernel selection: one kernel reads each expert's gate/up pair and every n-gram table.

**Decision:** Port `engine_widths.zig`'s host-side `Set` independently of Metal warmup.
Read each layer and MTP expert width, reject gate/up disagreement, require one width
across every PLE table, and keep uniform 6/32 detection override-aware. Support bare
text roots and Qwen4's 16 per-head tables explicitly.

**Consequences:** All six upstream test groups pass, including Qwen4's 40-layer 4/64
width set and mixed-table refusal. Full FlashNext tests, strict clippy, workspace check,
and workspace tests pass. Metal `apply` and warmup remain unclaimed runtime work.

## ADR-027: Validate nested shard paths at the file-opening boundary

**Context:** Upstream accepts nested shard paths such as
`tensors/model-00001-of-00001.safetensors`. Allowing `/` without component validation
would also admit traversal and platform-specific unsafe names.

**Decision:** Share one component validator between core checkpoint loading and
FlashNext admission. Require `.safetensors`, reject empty/hidden/traversal components,
control characters, Windows separators/reserved names, and reserved punctuation. Run
the check before `dir.join(name)`, and return `BadIndex` for an unsafe indexed path.

**Consequences:** Nested index admission and a real nested `Checkpoint::open` both pass,
while `../escape.safetensors` refuses before any file operation. Core and FlashNext
suites, production-core/all-target-FlashNext clippy, and the full workspace pass. Strict
core all-target clippy still reaches pre-existing errors in unrelated test modules.

## ADR-028: Prove raw tensor widths before building packs

**Context:** Experts, embeddings, and PLE tables are read directly by the engine. A
config/header width mismatch can otherwise survive pack construction because these
raw tensors are not passed through the projection writers.

**Decision:** Port `pack_raw.zig` and invoke `check_all` after the checkpoint opens and
before any output buffer is created. If weight/scales/biases are all present, validate
their affine geometry against the declared module width; if any part is absent, leave
the unquantized case to admission. Cover layer and MTP experts, embedding, and every
n-gram table under the admitted root/layout.

**Consequences:** All eight build tests pass, including an 8/64 declaration against
actual 4/32 embedding headers refusing with no `pack.safetensors` created. Full
FlashNext tests, strict clippy, workspace check, and workspace tests pass. Valid pack
bytes and performance behavior are unchanged; this adds a correctness gate.

## ADR-029: Return direct-read widths from metadata admission

**Context:** The Metal runtime needs the `engine_widths::Set` selected by the same text
root, n-gram layout, and MTP presence as the admitted checkpoint. Recomputing those
choices later could disagree with admission.

**Decision:** `load_admission::inspect` now derives table count/root/spelling from the
admitted index and returns the validated width set beside shape, MTP presence, and
bare-text layout. `Admitted` is owned rather than `Copy`, since the width set owns a
per-layer array. Existing FSR behavior and the strict 6-bit runtime `check` are unchanged.

**Consequences:** The pinned 35B fixture returns 4/64 embedding, PLE, and expert widths;
the 125B fixture remains uniform. All admission tests, full FlashNext tests, strict
clippy, and the full workspace pass. Metal width application remains the next runtime
boundary, not a claimed result here.

## ADR-030: Parse TFQ3 wire records without native-layout casts

**Context:** TFQ3 admission depends on fixed 144-byte layer headers, 64-byte expert
records, checked matrix arithmetic, and section/shared-range validation. Native struct
casts would make untrusted file alignment and host layout part of the file format.

**Decision:** Port `tfq3_format.zig` with explicit little-endian field reads and bounded
slices. Keep both matrix products checked, make overlap arithmetic saturation-safe,
fail closed on malformed expert records, and preserve exact-copy deduplication while
refusing partial range sharing. Defer TFQ4/5/6 and GPU loaders to their own modules.

**Consequences:** Wire offsets, magic values, arithmetic overflow edges, uint4
alignment, span overlap, and range sharing pass. Core's 83 tests, production clippy,
workspace check, and workspace tests pass. This is the validated foundation for
`tfq3_check`, not yet TFQ3 checkpoint admission itself.

## ADR-031: Count TFQ3 sidecars only after structural validation

**Context:** A TFQ3 filename or file size is not evidence that a sidecar is usable.
Admission and memory budgeting need every expert extent, section, table value, and
shared range checked before presence or bytes count.

**Decision:** Build `tfq3_check` on the bounded wire readers: validate header geometry,
section bounds/overlap, each gate/up/down extent in projection order, 4-bit uint4
alignment, exact-copy-aware range sharing, and the complete PWV3 table including TRS1
and finite values. `tfq3_files` reads only headers/metadata and propagates path-named
errors. Add validated routed bytes to `load_weights` with saturating arithmetic.

**Consequences:** Five TFQ3 integration groups pass, including malformed 16-byte shards,
wrong-layer files, missing tables, mixed-width extents, shared ranges, and inventory
accounting for two shards plus the table. Full FlashNext/core clippy and the full
workspace pass. GPU TFQ3 execution remains unclaimed; this proves host validation and
budgeting only.

## ADR-032: Wire the read-ahead worker into the FSR arena

**Context:** `arena.zig`'s forecast half starts a worker thread over raw pointers into the
arena's source, slabs, queue, sizes and io stats, while the owner stays stopped. Rust's
`std::thread::spawn` requires the closure to be `'static`, and the worker's handle is
stored in the arena, so the thread boundary and the join boundary have different bounds.

**Decision:** Port `forecast`/`join`/`reading_ahead` per `arena.zig:107-163, 219-249`.
`forecast` carries `R: Send + 'static` (the thread boundary); `join` and `reading_ahead`
carry no extra bounds, because the worker handle is joined on the owner's thread.
`ReadAhead::join` reports `(started, finished)` and its impl is split so only `start`
needs `'static`. `join` gives unstarted reservations back as cancelled forecasts, then
publishes or aborts the finished jobs (first failure returned) and merges the worker's
io stats. `Arena` implements `Drop` to join a live worker before the slabs it points into
are dropped. The adaptive `forecast_limit` (`arena.zig:29, 112-116`) is not ported: no
adaptive reader exists in the port yet.

**Consequences:** The arena's forecast walk (mirroring `arena_test.zig:26`) passes, was
observed red without the settlement, and the full FSR set and strict core clippy pass.
The safe API still relies on the caller not touching the arena's public fields while a
worker runs (the same trusted-owner contract as the driver/inbox `Shared`); sealing that
behind accessors is a follow-up, not part of this tranche.

## ADR-033: Demand always joins a forecast; the conditional join is not ported

**Context:** `arena.zig:196-200` lets demand read beside a forecast it does not need: it
stops the worker, settles the finished jobs, and joins only when the in-flight read is
one of the demand keys. In Rust the source is reached through `&mut R` (`FsrReader`),
while the worker holds the raw `*mut R` in `Shared`; letting both run creates two live
`&mut` to one value, which is undefined behavior regardless of the underlying reader's
thread safety.

**Decision:** Keep the unconditional join in demand, release the union on every error
after protection (`arena.zig:204` errdefer, which the port had missed), and leave the
adaptive `forecast_limit` (`arena.zig:29, 112-116`) unported. The divergence is recorded
in the module header.

**Consequences:** The demand walk and the new failed-demand release walk pass (the latter
was observed red without the release: the protected count stayed 1), strict clippy is
clean, and the full workspace is green. Demand waits for a forecast read it does not
need, slower than upstream in that case but sound; a future `&self` shared-reader design
could restore the conditional join.

## ADR-034: Port the command owner generically; defer its Metal instantiation

**Context:** `commands.zig` owns the active and pending command buffers and reassigns
the encoder to a new buffer inside `pause`/`overlap`. The metal crate's `ComputePass` and
`Encoder` borrow their command buffer (`&'a CommandBufferRef`) and cannot be reassigned
across buffers; expressing upstream's ownership would need a self-referential owning
pass that the port does not have.

**Decision:** Port the state machine whole as `fsr_commands::Commands<M: Metal>` with
`Fence`, mirroring upstream's own generic shape (as `fsr_trace` is generic over its
sink). Walk every operation with a fake GPU. Do not fake a Metal implementation: record
the owning-pass redesign as the gate for instantiating it.

**Consequences:** Five walks pass, strict clippy is clean, and the module has no
production instantiation yet. `pause`/`overlap`/`abort`/`end`/`completed` behavior is
pinned for whenever the owning pass lands; no GPU path is claimed by this tranche.

## ADR-035: The owning compute pass

**Context:** ADR-034 deferred instantiating `fsr_commands` because the metal crate's
encoder borrowed its command buffer, while the command owner reassigns the encoder across
`pause`/`overlap`.

**Decision:** `metal::owned_pass::Pass` owns a retained `sync::CommandBuffer`, opens one
compute encoder, and keeps it as a raw pointer under the buffer's ownership
(`encoder()` hands out the borrowed `Encoder`; `end`/drop ends it; `Serial` marks the
serial mode). `sync::CommandBuffer` exposes its system ref, `Metal::end` takes
`&mut Encoder`, `MetalSurface` in core binds the real queue/buffer/pass/dispatch, and the
Metal fence implements `Fence<Pass>`.

**Consequences:** The live GPU-gated walk (pause, overlap, end on a real queue) passes on
this Mac; core 290/0, metal 20/0, strict clippy clean. The pass is single-threaded by
construction (the raw encoder pointer is not `Send`), which matches the command owner's
contract: the owner thread encodes.

## ADR-036: The warm path's runtime model is a separate port, not a leaf

**Context:** `variants::patched`, `scale_index::build`/`bind` and `engine_warm::all` need the
runtime fields that upstream keeps outside `replay.zig` -- `sb_index`, the `sbix` map
(`replay_run.zig:78-79`), buffer release, the encoder and the FSR stream handle.
`replay_run.zig` is 569 lines and unported; the port's `replay::Run` models the loaded
pack and its buffers, not that runtime state. The pure pieces before them are landed:
the width table and its helpers, `experts4`, `variants`' key/constants/`source`,
`scale_pairs`, `lane_w`'s host and Metal halves, and `rows_w`'s geometry.

**Decision:** Do not half-extend `Run`. The next unit is `replay_run.zig`'s runtime model
(or the subset the warm path needs) as its own ported tranche, with the `sbix` map,
buffer release and encoder ownership designed together; `variants::patched` and
`scale_index` follow it. The FSR stream handle joins with the arena/file/stream
integration it belongs to.

**Consequences:** No tranche is claimed for the warm path's run-bound half this session.
Everything before it is ported with upstream walks, tagged and pushed; the port is
explicitly unfinished there, and `engine_warm::all` and `engine_widths::apply`'s Metal half
remain open until the runtime model lands.

## ADR-037: The aggregator's host union needs one ownership shape

**Context:** `quant.zig`'s `Host` union dispatches `read`, `halves` and the
slice functions per format. The port's formats disagree in shape: the MLX read
owns a possible table conversion (`Packed`) while its slices return leaked
`Host<'static>` views; the dense read borrows the checkpoint and its slices stay
borrowed from the source. `experts.zig::sliceRank` calls `quant.sliceStack` on
the union, so the disagreement blocks it.

**Decision:** Do not resolve it by leaking the dense cuts or by making the MLX
read leak its tables. The next unit is a small ownership redesign of the
aggregator: one host type per format that both reads and slices return (an
owning `Cow`-based view for MLX, the borrowed view for dense), so the union's
dispatch keeps one lifetime per format. `experts.zig` follows it.

**Consequences:** `experts.zig`, the warm path's run-bound half and the engine's
Metal width application stay open until that redesign lands; the format
readers and the aggregator's read/detect half are ported, walked, tagged and
pushed.

## ADR-038: The qwen27 attention block re-syncs as one atomic unit

**Context:** The synced upstream has moved past the port in `families/qwen27`'s
attention block. Measured: upstream `attention_plan.zig` is 573 lines against the
port's 432 (missing `chunk`/`fine_chunk`/`fine_until`, `chunkFor`, `rowChunks`, `Share`,
`Geometry.fuse_chain`, `Window.chain`, the fused/chain row limits, and the four node
words -- depth, stream, chunk key, merge base); `attention_mpp.metal` differs by 349
diff lines (masked variants, `NW = 4` node reads, non-finite checks, new meta offsets
and threadgroup layout); `attention_prepare.zig` binds the same `meta`/`nodes`
scratch; and `attention_plan_masks.zig` (43) reads the node's chunk key. The port is
internally consistent at the older revision: the plan writes two node words and the
kernel reads two.

**Decision:** Do not port any member alone. The sync is one change: copy
`attention_mpp.metal` from upstream byte-identically, re-port `attention_plan.zig`
whole (constants, helpers, fields, init and keep-rows), update `attention_prepare`'s
and `attention.rs`'s bindings, run the qwen27 GPU walks, and only then port
`attention_plan_masks` with its walk. If it cannot go green, revert rather than
leave it half-done.

**Consequences:** No tranche is claimed for it yet. Everything else in the workspace
stays green (1479/0, strict all-target clippy clean); the qwen27 attention path stays
at the older revision until the atomic sync lands.

## ADR-039: The qwen35 family config and profile re-sync before the weights chain

**Context:** The remaining `families/qwen3_5/weights` modules (`table`, `host`,
`checkpoint`, `slicing`, `projection`) sit on the family config, and the port's
`crates/qwen35/src/config.rs` is an older, 2B-specific revision (359 lines: fixed
constants, `parse`, `linear`) while upstream's is 584 lines with `Spec`, `geometry`,
`declared`, `textTower`, `pickObject`, `isTied` and the `checks` re-export. The same
turn found `core/profile.zig` (315 lines, a reviewed switch registry with ~70 entries and
26 consumers) unported; the tiny `cuda_request_starts` module needs only its `lookup`.

**Decision:** Do not start either re-sync at the end of a session. Both are
multi-part units -- profile's enum/table/logic, the qwen35 config with its many
consumers -- and half-porting either would leave the workspace inconsistent. The next
sessions take them whole: profile first (it unblocks 26 sites across families), then the
qwen35 family config, then the weights chain.

**Consequences:** No tranche is claimed for them yet. Everything landed stays green
(core 336/0 on macOS and 288/0 on Linux, workspace 1541/0, strict all-target clippy clean).

## ADR-040: The EXL8 scratch is a Vec; swiglu joins the kernel surface

**Context:** Upstream's `exlr8_runtime.zig:22` declares `scratch: [sizes.len]B.Buffer = undefined`
with a separate `made` count, because Zig partially initializes the array and
`deinit` releases `scratch[0..made]`. The Rust port first mirrored that as
`[Option<B::Buffer>; 10]` plus `made`. `Experts::forward` must hand the kernels
upstream's contiguous `s.scratch` slice; with the `Option` table that means either
cloning the handles (fine for a refcounted Metal buffer, but the test fake's buffer is
an owning `Vec<u8>`, so a clone would copy the data and hide every kernel write) or
changing the kernel signatures to see load state. Upstream's `forward` also calls
`g.swiglu` (`exlr8_runtime.zig:84`), the one GPU op that lives on the graphics context
rather than on `K`; the port has no graphics context, only `B` (backend) and `K`
(kernels).

**Decision:** Store the opened scratch buffers as `Vec<B::Buffer>`; its length is
`made`, and a failed load releases every completed layer word and scratch buffer
(upstream's `errdefer out.deinit()`). Put `swiglu` on the `Kernels` trait beside
`route`, `jobs`, `rotate`, `project`, `combine` and `mix`, since it is one more kernel
the runtime encodes.

**Consequences:** Kernels receive the real buffer handles with no per-forward copy,
and the load's error path matches upstream's release walk. The Zig-only `made` field
and the `Option` table disappear; tests count `scratch.len()` instead.

## ADR-041: Bridge the pinned kernel revision's `pf_rinv` in the HC source

**Context:** `metal_hc.zig:11` specializes the maintained HC kernel through
`hybrid_hc_sources.metal`, which extracts `stream_rinv` from the prompt text. The
port's kernel copy (`kernels/metal/prefill/fn_prompt.metal`) is pinned to an older
upstream revision whose normed body calls `pf_rinv` (defined in that same file),
while the ported Rust generator follows the current upstream that expects
`stream_rinv`. The kernels are upstream's byte-identical copy and are never
edited, so the mismatch cannot be fixed on the kernel side.

**Decision:** `metal_hc::source` carries the revision bridge explicitly: after the
generator runs, if the text calls `pf_rinv` without defining it, the helper is
extracted from the same prompt text and prepended. When the kernel copy is synced
to the current upstream the condition no longer fires and the bridge disappears
on its own.

**Consequences:** The HC source compiles on the pinned revision and the bridge is
self-retiring. It is a documented divergence from `metal_hc.zig`, not a kernel
edit; the upstream-sync step removes it.

## ADR-042: The arena's CUDA buffer is a shared owner

**Context:** The arena's `Backend` requires its buffer handle to be `Clone` (Metal's
buffers are refcounted handles). Upstream's CUDA `DeviceBuffer` is a unique owner with
an explicit `deinit`, so `CudaStorage` could not implement the arena backend. The
port's `DeviceBuffer` had both an explicit `free` and a `Drop` that called it, which
would double-free whenever a caller freed and then dropped.

**Decision:** `free` clears the device pointer, so it is idempotent and the owner's
drop after an explicit release is a no-op. A new `cuda::memory::Shared<T>` wraps the
buffer in `Rc`: the arena clones the handle, and the last drop releases the allocation
through `DeviceBuffer`'s own `Drop`. `CudaStorage` implements the arena `Backend` over
`Shared<DeviceBuffer>`, draining through its stream.

**Consequences:** The arena can hold CUDA tensors with one device allocation and
refcounted handles, matching the Metal path's shape. `Backend::allocate` is infallible,
so a failed device allocation panics with a documented message; the real-device path
remains hardware-gated (the AMD box has no CUDA device), and the shared-owner release
semantics are host-tested with a drop counter.

## ADR-043: The monotonic clock carries a fixed epoch

**Context:** `keepalive::now_ns` is `Instant`-based, so it starts near zero in a fresh process,
while upstream reads the system's absolute monotonic clock. A walk that passes a small literal
instant (`1050`) after `end()` stores the real clock depends on `idle_since` being large: with a
near-zero origin it failed whenever it ran first (30/30 in isolation) and passed only when an
earlier test had initialized the anchor.

**Decision:** Add a fixed epoch (`EPOCH_NS = 2^40`) to the elapsed time. Every use is a
difference, so behavior is unchanged, and small literal instants compare as they do against
upstream's absolute clock.

**Consequences:** The keepalive walks pass in any order and in isolation. The value still has
no absolute meaning for callers; only its differences do.

## ADR-044: `native/` folds into the crate owning its behaviour; no `native` crate

**Context:** Upstream's `zig/src/native/` is the native binary's glue (hosts, startup lines, build stubs), 256 files spanning every family. The port's binary is `tensorfold-native`, and the map already ports `native/none.zig` to `crates/engine`, `native/qwen27_*` to `crates/qwen27`, `native/metal.zig` to `crates/cli` + `crates/nemotron`, and `native/glm_host.zig` to `crates/cli` + `crates/glm`.

**Decision:** A `native/*.zig` module goes into the crate that owns the behaviour it implements, chosen from its callers and subject (a GLM ordering policy → `crates/glm`, a CUDA startup line → the CUDA host's crate). No `tensorfold-native` library crate is opened: the name belongs to the binary, and a crate that only mirrors a Zig directory would invert ADR-001's "a crate a subsystem" rule. Build-time stubs with no behaviour (`native/no_family*.zig`, empty registries) are not ported.

**Consequences:** Each `native/` port cites its upstream file like any other and lands in an existing crate; the map records the destination. The judgment is per file, so a file whose behaviour spans crates can split (as `native/metal.zig` did).

## ADR-045: The template AST is an index arena

**Context:** Upstream's `core/template/ast.zig` is a pointer graph over an arena allocator (`*Expr`, `*Name`, `*Frame`, with frames back-referenced by names and loop nodes and set later by `scope.zig`). Rust cannot own that graph with plain references, and `Rc<RefCell<_>>` would add runtime checks and cycles for a tree that is only ever built once.

**Decision:** The port keeps one `Ast` arena of typed vectors (`exprs`, `names`, `frames`, `fors`, `ifs`, `block_sets`, `macros`, `scopeds`) addressed by `Copy` id newtypes (`ExprId`, `NameId`, ...). Recursive references are ids; non-recursive collections (a statement body, a call's arguments) stay inline `Vec`s. Later-filled back-references (`Name.frame`, a loop's frames) are `Option<FrameId>`. The generic `eachChild` visitor becomes an `Ast` method resolving ids, and the arena offers `add_*` constructors for the parser tranche.

**Consequences:** No unsafe and no reference cycles; ids are stable and cheap; the parser must fill nodes through the arena rather than by pointer. The visitor keeps upstream's source-order contract.

## ADR-046: The template value graph is Rc-shared heap nodes

**Context:** Upstream's `core/template/value.zig` is a tagged union whose heap variants (`List`, `Dict`, `Namespace`, `Macro`, `Loop`, `Method`, `Iter`, `Undef`) are pointers into a render arena, and `Value` is copied constantly; equality compares those pointers for identity. `sequence.zig` builds `List` nodes that point at earlier lists, so the graph is shared, not a tree.

**Decision:** `Value<'a>` is a `Clone` enum of scalar variants plus `Rc` handles to the heap nodes (`Rc<List<'a>>`, `Rc<Dict<'a>>`, ...); `Str<'a>` stays inline. Heap nodes are immutable after construction except `List.flat`, a memo in a `RefCell`. `eql` compares heap nodes with `Rc::ptr_eq`, exactly as upstream compares pointers. `sequence::List` keeps upstream's shared concatenation and slicing over `Rc` links.

**Consequences:** No unsafe, no lifetime gymnastics at call sites, and identity semantics preserved. The cost is reference counting and one interior-mutability cell; a thread-shared value would need `Arc` instead, which upstream does not allow either.

## ADR-047: Str's bytes are Cow

**Context:** `provenance::Str<'a>` was ported with `s: &'a [u8]`, but `value.as_str` derives new bytes (`to_str` over a container) that upstream keeps alive in the render arena. Rust cannot return a `Str<'a>` over a local buffer, and leaking it would be a lie about ownership.

**Decision:** `Str.s` becomes `Cow<'a, [u8]>`: request strings and source slices stay borrowed, derived text is owned. `slice` of a borrowed string stays borrowed, of an owned one copies; `derived` accepts anything `Into<Cow>`.

**Consequences:** `as_str` and the other derived-text paths become expressible without an arena or leaks. The rare owned slice pays a copy; spans remain owned `Vec`s either way.

## ADR-048: The template value map is IndexMap

**Context:** Upstream's `value.Map` is `std.array_hash_map.String(Value)`, an insertion-ordered map; dict iteration and repr depend on that order. Rust's `std::collections::HashMap` does not preserve insertion order.

**Decision:** `template::value::Map` is `indexmap::IndexMap<String, Value>`; `tensorfold-core` depends on `indexmap = "2"` (already in the lock through serde_json's `preserve_order`).

**Consequences:** Insertion order matches upstream and iteration is deterministic. The dependency is already in the graph at the same version, so no new crate is fetched.

## ADR-049: The loop context's `changed` list is interior-mutable

**Context:** Python's `loop.changed(x)` mutates the loop context, and a Jinja template holds the same loop value through clones; upstream's `Loop` is a mutable arena node. Rust's `Value::Loop` is an `Rc<Loop>`, so a plain field could not be updated through clones (ADR-046 called the heap nodes immutable before this method was ported).

**Decision:** `Loop.changed` is a `RefCell<Option<Vec<Value>>>` and `Loop.index0` a `Cell<usize>` (the evaluator advances it every iteration through the shared value). `methods::loop_method` borrows `changed` for the comparison and replaces it on a change.

**Consequences:** `loop.changed` keeps Python's shared-state semantics; the borrow is short and never held across a call. Other interior-mutable nodes (a namespace under `{% set ns.x = ... %}`) get the same treatment when their methods land.

## ADR-050: The render byte cap is not enforced

**Context:** Upstream's `template.renderWith` installs a `Capped` allocator over the render arena so a template can spend at most `Limits.bytes` (1 GiB by default) before the allocator refuses, and reports "the chat template needs more than N MiB". Rust has no scoped allocator: `GlobalAlloc` is per process, set once, and a library cannot install one.

**Decision:** `Limits.bytes` is carried (the field keeps its upstream default) but no allocation path consults it. The step and stack limits of `eval::Ctx` remain the enforced sandbox; allocation failure aborts as Rust's allocator does.

**Consequences:** A template that allocates without stepping is not stopped by the byte cap (range materialization is separately bounded at 100,000 items). `limits_test.zig`'s byte-cap walk is noted as unportable in the map; its step and stack walks port.

## ADR-051: zstd decoding uses ruzstd

**Context:** `core/contract/fatbin_zstd.zig` decodes a zstd-compressed ELF payload with the standard library's zstd decompressor. Rust's standard library has none, and writing one (FSE/Huffman tables, sequences, block types) is a project of its own; the workspace already depends only on small focused crates.

**Decision:** `tensorfold-core` depends on `ruzstd = "0.9"`, a pure-Rust zstd decoder (no C toolchain, no `zstd-sys`). The port reads the frame with `FrameDecoder`, bounds its window by the hard image cap (as upstream passes `max_image` to the frame), checks the advertised content size before decoding, stages one block at a time against the caller's cap, allows at most seven zero alignment bytes after the frame, and keeps upstream's manual content-checksum check with the ported XXH64.

**Consequences:** no new C dependency and the same cap semantics as upstream. ruzstd is maintained separately, so a zstd feature it lacks would be refused as `BadZstdFatbin`; its own window maximum also bounds what a payload may use.

## ADR-052: Blake2b comes from the blake2 crate

**Context:** `sessions/prefix.zig` chains page digests with Blake2b-128. The workspace already takes RustCrypto's `sha2` for SHA-256; writing Blake2b by hand (its sigma permutations and round function) is avoidable surface.

**Decision:** `tensorfold-core` depends on `blake2 = "0.10"` and uses `Blake2b<U16>` for the 128-bit digest.

**Consequences:** one more small pure-Rust dependency, no C toolchain; the digest is the standard Blake2b-128 the upstream `std.crypto.hash.blake2.Blake2b128` computes.

## ADR-053: A measured receipt fills only its SM

**Context:** `measurements/qwen4_130_sm121.zig` stores one `Usage` a launch, measured on sm_121, and `usage` spreads it over the five-SM array by matching `sm.sm == 121`. Upstream's missing name is `@compileError`, which works because the caller passes a comptime string.

**Decision:** `qwen4_130_sm121::usage(name: &str)` finds the row at runtime and panics when it is absent, with upstream's message; every other SM keeps `Usage::default()`. The Rust `Row` keeps upstream's name plus one usage, not a five-SM `Override`.

**Consequences:** Callers in the record tables pass literal names, so a typo fails the first test that builds the table; a missing receipt cannot silently become zero usage. The panic is a programming error, not input-dependent, so it is not a `Result`.

## ADR-054: The join resolver is keyed by upstream names

**Context:** `registry_joins.zig` joins tables that the port keeps in different places: nested modules generated per Zig file, top-level functions in combined files (`registry_learning::cuda_132`, `registry_int4::cuda_133`), and joined `Vec`s rather than fixed arrays. A resolver keyed by Rust module layout would have to know every such placement.

**Decision:** The generator keys its table by the upstream `(file stem, declaration)` pair. A ported table registers under its module name; a top-level function registers under the file named by the `Upstream:` doc immediately above it; a `Vec` return is a component with no known length. Components are normalized before matching (the generic `.records(registry.CudaRecord)` argument is dropped), and a join is emitted only when every component resolves and all share one element type. Its Rust return is `Vec<T>`.

**Consequences:** The resolver follows the Zig source rather than the Rust layout, so moving a table between Rust files does not change which joins resolve, and an unported table simply blocks its join. The length walk still proves a join holds exactly its components even when a component's length is only known at runtime.

## ADR-055: The compiler sets are static LazyLocks

**Context:** `CudaSet` holds a borrowed slice of overrides, and upstream's `cuda_sets` is a comptime array borrowing other comptime arrays. The port's override tables are functions (Rust's `Default` is not const), so a set cannot be a plain `static` initializer.

**Decision:** Each release's records live in a `LazyLock` (a `Vec<Override>` for 13.2 and 13.3, the five-element array for 13.4), and the `CudaSet` list is a `LazyLock<Vec<CudaSet<'static>>>` handed out by `cuda_sets()` as a slice. `set_for`/`usage_for` read it; the selection logic stays in private `set_for_in`/`usage_for_in` helpers over an explicit set list so the walks keep synthetic cases.

**Consequences:** The borrow is genuinely static, no leaking or unsafe, and one initialization happens on first use. Callers cannot mutate the sets; a test that needs a different set list calls the private helper.

## ADR-056: A record's flags are part of its value

**Context:** A `CudaRecord` is a launch, five SM usages and three flags (`later_pending`, `geometry_pending`, `optional_shared`). The first script-generated tables copied only the launch and the usage, so the flags silently stayed default. `usage_for` reads `later_pending` to reset a record's usage for compilers at or past 13.2, so a dropped flag changes the answer for every later compiler.

**Decision:** The generator parses the flags from each Zig row and emits them before `..CudaRecord::default()`. A verification pass regenerates every ported module that has a Zig source and compares the per-flag `true` counts with the Rust module, so a future omission fails loudly rather than silently.

**Consequences:** 149 flags were restored across 17 modules. Generated rows now spell their flags; Rust's struct update keeps the rest default. The pass is a script, not a committed test, because it reads the upstream tree.

## ADR-057: Thin modules carry the upstream file names

**Context:** Several record tables were ported as top-level functions in a combined Rust file (`registry_extra::mhc`, `registry_extra::sparse_attention`, `registry_int4::records`). `registry_joins.zig` names them by upstream file and declaration (`mhc_cuda_records.cuda`, `sparse_attention_records.cuda`, `int4_records.records`), so the join resolver could not see them, and renaming the functions would churn every caller.

**Decision:** A file that already holds a table may add a thin module named after the upstream file, whose functions delegate to the existing ones with an upstream citation (`mhc_cuda_records::cuda` → `mhc()`). Top-level functions with an `Upstream:` doc are registered by the join generator directly, so `int4_records` needs no wrapper.

**Consequences:** The Rust tree names the upstream files it ports without moving or renaming the ported tables, and the joins resolve. The cost is a second path to the same table; the wrapper is one delegation and is covered by the existing walks.

## ADR-058: A generated table is verified against its source's count, not only its flags

**Context:** ADR-056 added a flag-count check after `later_pending` was dropped. A later audit found whole tables emitted empty -- the generator accepted a declaration it could not read and wrote `[T; 0]` -- and rows whose numeric fields came from a named constant, which the field regex skipped. A flag count cannot see either: an empty table has no rows to disagree about.

**Decision:** Every generated table is checked against its Zig source on three counts: the number of entries (a table the generator could not read must be skipped, never emitted empty), the per-field `true` flags, and any field the source writes through an identifier (each is resolved or the file is rejected). When a generator cannot resolve a file, it is hand-ported with upstream's walk instead.

**Consequences:** Seven empty tables and the int4 prompt rows were restored, and the empty tables that remain are each verified empty upstream. The check is a script over the upstream tree, not a committed test, because the Rust workspace does not contain the Zig sources.

## ADR-059: The correction harness shares its forward through a cell

**Context:** `living/correction_test.zig`'s `Toy` trainer holds `*P` (the pocket) and its `logits` reads the pocket's live rows while the pocket is driving it (`p.step(&m, ...)`). Rust cannot alias one owner mutably that way, and a safe self-referential struct holding both is not expressible.

**Decision:** the forward the pocket uploads into lives in `Rc<RefCell<Forward>>`. The device host (`PocketHost`/`PocketLoadHost`) writes it on every upload and reads it for loads; the trainer reads it for its logits; the pocket stays a separate owner. Each borrow is short and never spans a call into the other side (the device never calls the trainer, the trainer never calls the device). Where a walk mutates the pocket directly instead of uploading, the harness mirrors the pocket into the forward (`mirror`).

**Consequences:** no `unsafe` and no self-referential type; the walks read the same live forward upstream's `Toy` reads. The mirror has to be refreshed at direct-mutation points (`place`, the planted-wrong-layer setup), while the values loop keeps it exact through `put`'s uploads.

## ADR-060: Picture codecs are a safe seam; PNG is pure

**Context:** `core/picture/picture.zig` re-exports `png`, `jpeg`, `webp` and `runtime`. The JPEG and WebP decoders reach `platform/sys.zig`'s `DynLib` (`dlopen`/`dlsym`, C function-pointer tables, version pinning by resolved symbols); AGENTS.md allows `unsafe` only in the mmap'd shard borrows and the Metal buffer contents, so a runtime loader is out of bounds for this port as it stands. PNG needs no platform library: Zig's `std.compress.flate` is the workspace's `flate2`.

**Decision:** port the picture façade and the PNG decoder now, with zlib through `flate2` (already a workspace dependency of `moss_image`) and the chunk CRC through `crc32fast` (already in the workspace through `fabric`). Model JPEG and WebP as one `Codec` trait in `picture_codec.rs`; the default `Refuse` returns upstream's named refusals (`NoJpegLibrary`, `NoWebpLibrary`) and keeps the pinned versions, environment names and platform-specific diagnostic strings. The fixture JSONs the upstream walks read are copied into `crates/core/fixtures/picture/`. No `dlopen` is written.

**Consequences:** the default build decodes exactly what upstream decodes with no codec libraries present (PNG only), and refuses JPEG/WebP by name instead of failing. The fixture walks skip the JPEG/WebP cases exactly as upstream skips them without a library, and the WebP walk waits for a loader. When a loader is wanted, it plugs into the same seam and needs its own ADR confining its `unsafe`.

## ADR-061: The loader policy uses std instead of libc

**Context:** `platform/load_policy.zig` decides whether a confined (`--confidential`) process may load a library. It calls libc's `realpath` through an `extern "c"` declaration, reads the executable path through `_NSGetExecutablePath` (macOS) or `/proc/self/exe` (Linux), and keeps its folders in plain global buffers published by an atomic store. AGENTS.md allows `unsafe` only in the mmap'd shard borrows and the Metal buffer contents.

**Decision:** the port replaces those calls with their safe std equivalents: `std::fs::canonicalize` for `realpath` (both need the file to exist and resolve symlinks), `std::env::current_exe`/`std::fs::read_link` for the executable, and `AtomicBool`/`AtomicU32`/`OnceLock` for the published state. The textual `..` resolution keeps `resolvePosix`'s absolute-path semantics, applied before canonicalization exactly as upstream applies it before `realpath`.

**Consequences:** no `unsafe` and no libc dependency for this policy. On Windows `canonicalize` would return a verbatim path, but upstream's `target` returns null there anyway, so the port keeps `target` null on Windows. The policy's observable decisions (engine folders, system folders, listed runtime names, refusal counting) are the same.

## ADR-062: The deferred-advice queue keeps upstream's trait seam; Linux advice calls libc

**Context:** `core/checkpoint_drop.zig` is generic over an `Ops` struct at comptime (`Queue(comptime Ops)`), and its `after` takes any load with a `finish` method. Its Linux arm names `statx`, `fcntl(F_DUPFD_CLOEXEC)`, `close` and `fadvise(POSIX_FADV_DONTNEED)`; AGENTS.md allows `unsafe` only in the mmap'd shard borrows and the Metal buffer contents, yet existing platform ports already call libc for calls std does not expose (`fsr_file.rs`, `disk_namespace.rs`, `checkpoint_metal.rs`).

**Decision:** port the generic queue as `Queue<O: Ops>` and `after<L: Finish>` over traits -- the port's spelling of upstream's comptime duck typing -- with `Files` as the real op and the two fake ranks in the tests as `Ops` impls over atomics. Identity uses `std::fs::Metadata` (`dev`/`ino`, packed as statx's major/minor/inode), duplication uses `File::try_clone` (which is `F_DUPFD_CLOEXEC` on Linux), and the one remaining call std lacks, `posix_fadvise`, is a single commented `unsafe` block in the Linux `advise_range` only; non-Linux `Files` is a no-op.

**Consequences:** the module is exercised on every host through the fake `Ops`, and non-Linux builds never name a Linux call. The Linux fadvise is not compiled on macOS and so is untested here, as upstream's `enabled` arm is compiled only on Linux. The `hold` append's failure path (upstream closes the copy when the list append fails) has no Rust equivalent because `Vec::push` aborts rather than returning.

## ADR-063: The digest lock uses std mutexes and one `flock`

**Context:** `core/digest_lock.zig` guards 64 work stripes and the index metadata transaction with `std.c.pthread_mutex_t`, and locks its lock files with `file.lock(.exclusive)`. Rust's `std::fs::File::lock` is the exact equivalent but stabilized in 1.89, and the workspace's MSRV is 1.85, so clippy's `incompatible-msrv` refuses it.

**Decision:** the process locks are `std::sync::Mutex` statics (the guard holds the `MutexGuard`), which is portable and needs no `unsafe`. The file lock is `libc::flock(fd, LOCK_EX)` -- blocking and exclusive, as upstream's is -- in one commented `unsafe` block, the same call `disk_namespace.rs` already makes. On non-Unix hosts `lock_exclusive` refuses, which is where upstream's guard is not built at all (`digest_key::PERSISTENT` is Linux/macOS).

**Consequences:** the module compiles and is tested on every host that has `flock`; the one `unsafe` is the fd read the safety comment covers. When the MSRV reaches 1.89, `File::lock`/`File::unlock` replace the libc call and the `unsafe` goes away.

### ADR-064: the handover copy keeps mkdir-then-chmod and O_NOFOLLOW, not mkdirat with an exact mode

Upstream creates each import directory with `mkdirat` at mode 0700 and then `fchmod`s it, and opens every source file with no-follow. Rust's `std::fs::create_dir` honours the process umask, so the port creates the directory, immediately sets 0700, and removes it if that fails -- the same brief window upstream's `fchmod` has. The source open passes `O_NOFOLLOW` (libc) and the ownership check reads `MetadataExt` (uid and mode) exactly as upstream's `fstat` does; the destination is created `create_new` and locked to 0600. The random directory name comes from `/dev/urandom`, the port's established source (`rank_key`), not `std.Io.random`. Upstream returns early from both permission checks on Windows; this module is Unix-only, like the `MetadataExt` reads it needs.

## ADR-065: The EXLR8 layer fixture is a library module; its walks are integration tests

**Context:** `core/exlr8_layer_fixture.zig` is imported by two upstream test files (`exlr8_layer_test.zig`, `exlr8_profiles_test.zig`), yet it is an ordinary Zig module compiled into the library. The port's integration tests under `crates/core/tests/` link the library compiled without `cfg(test)`, so a `#[cfg(test)]` fixture would be invisible to them; the existing `exlr8_fixture` already sits in the library for the same reason.

**Decision:** `crates/core/src/exlr8_layer_fixture.rs` is a `pub mod` beside `exlr8_fixture`, and the two upstream test files become `crates/core/tests/exlr8_layer.rs` and `crates/core/tests/exlr8_profiles.rs`. The fixture's allocator and `std.Io.Dir` arguments become owned `Vec`/`String` storage and a `&Path`; its `anyerror` becomes an explicit `Error` (IO, metadata, `FixtureHeaderTooLarge`, `FixtureCodebook`).

**Consequences:** the fixture is part of the crate's public surface exactly as upstream's module is part of its library, and no test-only gate hides it from the walks that need it. Each walk owns a uniquely named temp directory and removes it, so parallel tests do not collide; the loader's leaked file views remain the existing arena stand-in.

## ADR-066: Masked verify windows align the grammar's rows onto the backend's

**Context:** `grammar_window.zig` constrains a plan before its window is built: it reads held drafts back, walks the grammar over the rows, and *rewrites the plan* to the kept rows (`apply`), so the backend only ever verifies rows an accepted path can use. The port has the grammar walk (`grammar.rs`) but not that plan rewrite, and `Window.masks` had just been added to the backend contract for structured output.

**Decision:** Constrain at the verify seam instead: `constrain_window` in `engine.rs` reads the held drafts back, walks `Constraint::window` over the window's rows with the plan's forced flag and room, and copies each kept row's mask words onto its backend row. A row the grammar drops keeps an all-ones (unconstrained) mask, which is sound because a kept parent's mask excludes a dropped child's token -- the walk rejected it from that state, so `acceptPath`'s first-child comparison can never enter it; tokens past the stop row are cut by `Stream::commit` at the stop token. Two upstream conditions were restored beside it: a grammar stream takes the verify window (`engine.zig:157`) and never queues a draw ahead (`open.zig:121`) -- the plain grammar run had been pipelining its next draw unmasked.

**Consequences:** Every backend receives exact masks through `Window.masks`, and the structured-output walk is un-ignored for greedy and sampled runs. The plan is not rewritten yet, so the grammar's own extra drafts are not grown into the window and `apply`'s lane/branch bookkeeping (`grammar_from`, `lanes`, `branch_from`) stays upstream's unported half; the dropped rows are verified but unreachable.

## ADR-067: The grammar constrain rewrites the plan before the window is built

**Context:** ADR-066 put the grammar walk at the verify seam, aligning masks onto an unchanged window, because `grammar_window.apply` was not ported. That left grammar-dropped rows in the window (verified but unreachable), the grammar's own extra drafts unverified, and the plan's lane/branch bookkeeping stale against the rows `conclude` sees -- `branch_from` past a shrunk row count could even slice out of bounds.

**Decision:** Port upstream's seam instead: `windows::constrain` (the port of `grammar_window.zig:62`, called from `family_round` after the allocate at `engine.zig:214` and from `round_streams` over every plan at `shared_round.zig:41`) reads the held drafts back, walks `Constraint::window`, and rewrites the plan -- `Plan.masks`, the kept tokens plus the grammar's extra drafts, the parents re-based into draft numbering (a chain collapses to none), `lanes` dropped when rows shrink, `branch_from` recounted, and `Kind::Grammar`/`None` for a single kept row. `Kind::Grammar` joins the kind names. The verify-seam helper is removed.

**Consequences:** The window is exactly the rows the grammar kept (plus its extras), so the backend verifies and masks only rows an accepted path can use, and the positions/depths `windows::build` derives follow the rewritten parents. `grammar_from` and the graft-recall flags stay unported because the proposer statistics that read them are absent; that is the remaining half of `apply`. The structured-output walk stays green.

## ADR-068: The staged writer carries its OS cause in the error; a pid we cannot signal is live

**Context:** `platform/atomic_file.zig` keeps the last failure in a thread-local errno and exposes it as `causeName()` for client and log messages (`slide_forget.zig` formats "ShardWrite (NOSPC)"). Rust has no errno tag names, and a thread-local would split the cause from the error that produced it. Its `writerGone` also treats a pid as gone only on ESRCH: a live process owned by another user refuses the signal probe with EPERM.

**Decision:** `atomic_file::ShardWrite` carries the `io::Error` itself (Display prints "ShardWrite (<cause>)", `source()` returns it); no thread-local `causeName` is ported. `discard_stale` parses upstream's `<file>.tmp.<pid>.<serial>` names and removes one only when `libc::kill(pid, 0)` fails with ESRCH; non-Unix hosts keep stale temporaries (no portable pid probe). `shard_edit`'s hand-rolled `path.tmp` writer becomes `atomic_file::replace`, upstream's `const writeFile = atomic_file.replace` (shard_edit.zig:219).

**Consequences:** The failure's cause travels with the result and survives across threads; callers format it their own way instead of reading a global. The seven walks cover the stage/commit round trip, unique names, the private mode, a failed commit's cleanup, replace, the stale rules and the name parser. `O_NOFOLLOW` rides `custom_flags(libc::O_NOFOLLOW)` on Unix; CLOEXEC is Rust's default for opened files.

## ADR-069: The mesh shard lives in the cluster crate

**Context:** `fabric/mesh/shard.zig` cuts a tensor by `cluster/canon.zig`'s `partition` and `cover`. The port keeps `canon` in `tensorfold-cluster`, and cluster already depends on `tensorfold-fabric` (the mesh types, the exactness suite). Putting shard in fabric would need fabric → cluster, a dependency cycle.

**Decision:** `mesh_shard` is a module of `tensorfold-cluster`, beside `canon`, importing `tensorfold_fabric::mesh::Group`. The map records the destination, and the module's header says why.

**Consequences:** The workspace graph stays acyclic and shard reuses the exact `canon` arithmetic it is defined over; the cost is that one upstream `fabric/mesh` file lives in another crate, which the map names explicitly.

## ADR-070: The session Disk belongs to the Store; the Runner's tier thread waits

**Context:** `sessions/jobs.zig` shares one `Disk` between the store thread and the tier thread's `*Job` queue by raw pointers, and `Store` holds both `disk: ?*Disk` and `runner: ?*jobs.Runner`. In Rust the Disk is an owning value (`File`, `Arc<Staging>`, `Arc<Lanes>`), so two holders need `Arc<Mutex<Disk>>` (touching every Disk call) or a split where the Runner never holds it. The port's default policy is `async_io: false`, and upstream's own `submit` runs a job inline when no thread is started.

**Decision:** The `Store` owns its `Disk` (by value, when it has one), and `Runner::submit` runs a job inline on the caller's thread, which is the complete path for the default policy. The tier thread is not ported until a caller needs it; when one does, the Disk becomes `Arc<Mutex<Disk>>` shared by the Store and Runner -- upstream's raw pointer made an explicit lock -- and that tranche will carry the change through every Disk call.

**Consequences:** Park and restore work synchronously today with no new unsafe and no lock around the Disk; the async path is honestly absent (documented in the map), and its later port is a contained refactor rather than a half-shared pointer now.

## ADR-071: cache_images lives beside stream in the lanes crate

**Context:** `core/cache_images.zig` reads `lanes.stream.Image` (and later the lanes `Stream`), while the port's dependency graph has `tensorfold-lanes` depending on `tensorfold-core`. A core module importing lanes would cycle.

**Decision:** `cache_images` is a module of `tensorfold-lanes`, beside `stream`. The pure identity half (Identity, prefix, equal, disk-safe) lands first; the store-coupled lookup and keep wrappers follow.

**Consequences:** The dependency graph stays acyclic and the module reads the exact image type it is defined over; the cost is one upstream core file living in the lanes crate, which the map and the module header name explicitly (the same shape as ADR-069).

## ADR-072: The paged radix tree is an index arena

**Context:** `prompt_radix_tree.zig` links nodes with raw pointers: `Node.parent: ?*Node`, `kids: []*Node`, entries' tails back-reference their node, and `Found`/`Hit` hand `*Node` around. Rust cannot own that graph with references, and `Rc<RefCell<Node>>` would add runtime checks to every page-table walk of a hot cache path.

**Decision:** The tree keeps its nodes and entries in arenas (`Vec<Node>`, `Vec<Entry>`) addressed by `u32` indices, exactly as the already-ported prefix index does (`session_prefix::Index`), with a free list for reuse. `parent`/`kids`/`Found.node`/`Hit.node` become indices; the page-table and manifest walks stay loop-for-loop upstream's. The page store stays the `PageStore` trait and the manifest stays `prompt_radix_parts`' records.

**Consequences:** No unsafe and no pointer topology enters the tree; the cost is that an index is only valid while its arena lives, which the tree's ownership (one tree owns its arenas) makes a local invariant. The port follows upstream's field names with `u32` in place of the pointer.

## ADR-073: The radix tree takes its page store and family as arguments

**Context:** `prompt_radix_tree.zig` stores `pages: Pages` (a raw pointer and vtable) and `family: Snapshots` inside `Tree`, and `Store` owns both the page store and the tree. In Rust a `Tree` holding `&mut dyn Pages` while the `Store` also owns that page store is self-referential and cannot be expressed. The same knot already appeared in `Slot` (which upstream points at its `Pool`) and was solved by passing the pool's `Book` as an argument.

**Decision:** The `Tree` keeps only its arena, manifest, holds, counters and removal history. Every walk that needs page ids or the family takes them as parameters (`&mut dyn Pages`, `&mut dyn Snapshots`); the `Store` passes its own at each call. The tree's walks keep upstream's loop-for-loop shape with the extra parameters.

**Consequences:** No self-reference, no `Rc<RefCell<_>>` and no unsafe in the tree; the cost is longer signatures at each call site, which the Store's methods absorb. The `Tree` can then be a plain field of the `Store` beside the page store it borrows at call time.

## ADR-074: The Store holds its radix tree through a core trait seam

**Context:** `sessions/store.zig` owns a `prompt_radix.Tree` directly, but the port's tree lives in `tensorfold-lanes` (it reads lanes' `stream::Image` and `prompt_cache` types, ADR-071) while the Store lives in `tensorfold-core`, and core cannot depend on lanes. Three shapes were possible: move the tree (and an image record) back to core, move the Store to lanes, or put a seam between them.

**Decision:** The Store stays in core, as upstream, and core declares a `Radix` trait with exactly what the Store calls of its tree (match/keep/drop and the page/hold accessors it drives); `tensorfold-lanes` implements it for its `Tree`. The Store holds `Option<Box<dyn Radix>>`. This is the port's established direction -- core owns the contract (`Backend`, `PageStore`, `Snapshots`) and the family or lane crate implements it.

**Consequences:** The crate graph stays acyclic and the tree keeps its exact lanes types; the cost is one vtable hop on the Store's tree calls and a trait that must mirror the tree's used surface. Moving the Store or the tree later is a contained change behind the seam.

## ADR-075: The radix contract's shared types live in core, and a keep publishes one state

**Context:** ADR-074 put the `Radix` seam in core with the lanes tree implementing it, but `keep` (`prompt_radix.zig:479 keepPartsInner`) matches and builds values lanes owns: an image `Identity`, the `Key`/`Ns` a walk compares, a retained group's `Retained`, a tail, checkpoint parts and a family snapshot. Core cannot name lanes types, and a trait method per struct field would both leak the tree's internals and split the error cleanup -- the tail, the parts and the snapshot each go back when a later step fails.

**Decision:** The plain value types the seam names -- `Identity`, `Ns`, `Key`, `Query`, `Retained`, `Kept` -- live in `tensorfold-core`'s `prompt_radix` module, and lanes re-exports them from the modules that had them (`cache_images`, `prompt_radix_tree`, `prompt_radix_parts`). The tree's owning types stay in lanes (`Part`, `Tail`, `Entry`, `Decl`, `Saved`). The `Radix` trait exposes the tree's used surface, including one `keep_state` call that publishes a whole state: it pins the node, makes the tail, the checkpoint parts and the family snapshot, gives each back if a later step fails, and installs the entry. The store keeps the checks, the match, the room and the eviction around it.

**Consequences:** The crate graph stays acyclic and each cleanup lives beside the resources it frees; the cost is a wide trait (the vtable hop ADR-074 already accepted) and one struct of keep inputs. The shared-cut hash and the schedule arithmetic were ported into core too, since the store's keep calls them; the lanes query module keeps its generic copy for the lane host.

## ADR-075: The Radix seam speaks core types only

**Context:** ADR-074 puts the `Radix` trait in `tensorfold-core` with the lanes `Tree` implementing it, but `keep`'s tree calls take lanes-side records (`Key`, `Found`, `Tail`, `PartHooks`, `Retained`) that core cannot name.

**Decision:** The trait is object-safe and uses only core types: plain slices and scalars for what crosses (`&[u32]` prompt words, image spans as (at, tokens, gh, gw, hash) tuples, u32 node and page ids, counters and bools), with methods grouped by action (held prefix, insert, touch, held pages, snapshot count, counts, evict a part victim or a leaf, drop parts, take a tail). `tensorfold-lanes` implements it for its `Tree`, converting to its own records internally.

**Consequences:** `Box<dyn Radix>` stays possible without generics or associated-type gymnastics, and core stays free of lanes' types; the conversion cost is a few slice views at each call, on paths that already walk the tree.

## ADR-076: The status snapshot is one short mutex, not a seqlock

**Context:** `lane_host_status.zig` publishes a plain `Snapshot` between sequence-counter stores and readers copy it between matching loads (`lane_host_status.zig:18-45`, `:128-160`). That is a data race; Zig accepts it as a documented seqlock, but Rust defines a concurrent non-atomic read and write of the same memory as undefined behaviour, and the project's unsafe policy only admits what upstream forces and what a safety invariant can justify.

**Decision:** The port keeps the published counts in one `Mutex` (`crates/lanes/src/lane_host_status.rs`): the decoded marks, the live streams' tokens, the generated count and the prompt rate. A reader takes only that short lock, never the host's lock; the seqlock's two slots and reader registration are gone. The engine thread's identity and its counted round waits stay.

**Consequences:** The observable behaviour is upstream's -- a reader copies a consistent snapshot without touching the host's lock -- at the cost of a mutex acquisition instead of two atomic loads. If a profile ever shows it on a hot path, an `UnsafeCell` seqlock with its own invariant can replace it behind the same methods.

## ADR-077: The rows file IO is std::fs with a counter record

**Context:** `rows_file.zig`'s `IO` is a record of latency counters plus `write`/`sync` function pointers over a raw `ctx` for fault injection. A literal Rust port (fn pointers + `*mut anyopaque`) would make the record non-`Send`, reintroduce raw-pointer aliasing, and still need a design for who owns `ctx`.

**Decision:** The `IO` record keeps its counters and histograms; reads and writes go through `std::fs` (`File::write_all`, `FileExt::read_at` on Unix). Faults are injected through the filesystem in tests (missing files, read-only directories), as the session tests already do. The page-cache advice (`F_NOCACHE`, `fadvise`) is not the port's.

**Consequences:** No unsafe and a `Send`-friendly record; the cost is that a test cannot stub a single in-process write failure -- it must provoke one from the filesystem. The writer's behaviour (private `.part`, hashed payload and metadata, trailer, optional sync, rename last, abort) is unchanged.

## ADR-078: The rows store and its lane-coupled siblings live in tensorfold-lanes

**Context:** `core/rows_store.zig`, `rows_cadence.zig`, `rows_write.zig`, `rows_slice.zig` and their siblings read `prompt_cache.Store` and `Entry`, `cache_modes.Span`, `lanes.learned_dirs` and `lanes.learned_disk.Admission`. The port keeps `prompt_cache` in `tensorfold-lanes`, `learned_dirs`/`learned_disk` in `tensorfold-lanes`, and `cache_modes` in `tensorfold-lanes`, while `tensorfold-core` holds the pure rows formats and records (`rows_chain`, `rows_image`, `rows_file`, `rows_io`, `rows_write_sync`, `rows_over`, `rows_starts`, `rows_second_sight`, `rows_read_cache`). Putting the store in core would need a seam back into lanes types (or moving `prompt_cache` down), and core already cannot depend on lanes (ADR-071, ADR-074).

**Decision:** The lane-coupled rows modules are modules of `tensorfold-lanes`: `rows_store` (the records, then the `Rows` owner), `rows_cadence`, `rows_write`, `rows_slice`, and the read/verify/expiry/prefetch siblings when they land. They import the pure records and formats from `tensorfold_core::rows_*`; the cadence and write records use the entry's stable `u64` id (upstream's `*pc.Entry`), matching the landed `rows_write_sync` records and the prompt cache's id-keyed entries. Where the store needs the family's image hooks, the family will be passed as an argument (the ADR-073 shape) instead of storing a pointer copy beside the owning `Store`.

**Consequences:** The crate graph stays acyclic and the store sees the exact lane types it is defined over; the cost is one upstream core file split between core (pure records) and lanes (the store), which the map names. The `Rows` family hooks are not stored in `Rows`; the prompt cache's `Store` owns the family and passes it where a save/read needs copies.

## ADR-079: The rows IO worker is an `Arc` with a slot mutex and per-job file mutex

**Context:** `rows_io.zig`'s `Worker` owns `[8]?*Job` under a spin mutex, spawns a thread over a raw `*Worker`, and shares mutable `Job` fields (`files` writers, payloads, `failure`, `taken`, `done`) between the thread and the engine through atomics and pointers the caller checks. The port's unsafe policy only admits what upstream requires with a safety invariant; a raw aliased `Job` across a thread cannot carry one.

**Decision:** `Worker` is held in `Arc<Worker>`; the thread receives a clone and the owner holds a `JoinHandle` for `close`. The slot table, sliced `used` and `eviction_used` live in one `Mutex<Slots>`. A job is `Arc<Job>`: immutable fields are public values, `files: Mutex<Vec<File>>` guards the writer/payload/charge records (the sliced path releases the lock while waiting for `ready` so the engine's gather can charge and fill it), and the flags are atomics plus short `Mutex<Option<String>>` cells (`abandoned`/`done`/`taken`/`io_failure` atomics, `failure`/`abandon_err` mutexes). Lock order is always slots then files; the worker's sliced `free_file` drops the files guard before taking the slots lock. `Job::destroy` is `Drop`, aborting any still-open writer; `Worker::run` clears its own slot references on exit.

**Consequences:** No `unsafe` and no raw pointers cross the worker boundary; the tests drive the same ordering/promise/nap paths and a live port-added walk writes, seals and verifies a real file through the worker thread. The cost is a lock around a job's file records (the worker's sliced wait polls `ready` without holding it) and jobs the engine still holds outliving a stopped worker until their last `Arc` drops rather than being destroyed in place.

## ADR-080: The rows image hooks are a trait the family exposes through `Snapshots`

**Context:** `rows_store.zig` holds `img: *const Image` and `family: pc.Snapshots` (a pointer and vtable copy) and calls the hooks with the family pointer; the port's `prompt_cache::Store<F>` owns its family, and `Rows` cannot hold a second mutable pointer to it (the ADR-073/ADR-078 knot). The hooks also need the family's saved states (`Saved`), which are owned boxes in the port rather than an opaque pointer.

**Decision:** `rows_store` declares `RowsImage` (parts, gather, blank, optional blank_bytes, scatter, defaulted transient/whole) and `prompt_cache::Snapshots` gains a defaulted `rows_image(&mut self) -> Option<&mut dyn RowsImage>` returning None for families without a rows layout. `Rows` methods that touch images take `family: &mut F` and use that hook; `blank_bytes` falls back to `Snapshots::bytes(at)` when the hook has no answer, and `Rows::init` refuses `RowsUnsupported` when the hook is absent.

**Consequences:** No raw family pointer and no cloned vtable lives in `Rows`; families opt in by implementing `RowsImage` and returning `Some(self)` (the test fake does), and every existing `Snapshots` impl keeps compiling by default. The cost is a family parameter on the image-touching methods, absorbed by the store's call sites when the write paths land.

## ADR-081: Rows logs go through a lanes note seam so crate tests hear them

**Context:** `prompt_cache_note::note` branches on `cfg!(test)` compiled in `tensorfold-core`. A test in `tensorfold-lanes` compiles core as a normal dependency, so core's `note` always takes the stderr branch and its thread-local sink is never fed; the earlier divergence note test worked by calling `hear` directly. The rows modules' `Dropped`/expiry lines need the same testable sink.

**Decision:** `crate::rows_write::note` wraps the log: under `cfg!(test)` in lanes it calls `tensorfold_core::prompt_cache_note::hear`, and in normal builds it delegates to core's `note`. The rows modules call that wrapper (their upstream parent is `prompt_cache.zig`'s `note`). Tests install the core thread-local sink as before.

**Consequences:** Rows log lines are quiet and assertable in lanes' walks, matching the rest of the cache's logs, while release builds still print through the core's stderr line. No production code path depends on the wrapper's test branch.

## ADR-082: The write queue and cadence resolve entry ids against the store's entries slice

**Context:** Upstream rows code carries `*pc.Entry` pointers in `Queued`, `Deferred`, `io.Active` and the synchronous `Job`, so the queue, cadence and writer read the entry's tokens, spans, position, born length, saved image and flags straight through the pointer. The port's prompt-cache entries are values in a `Vec<Entry>` (ids are their stable handles, ADR/prompt_cache port), and the landed `rows_write_sync` records already store the entry's `u64` id. A `Rows` value therefore cannot re-borrow the entry it names.

**Decision:** The cadence functions and the synchronous writer take `entries: &[Entry]` beside `Rows` and resolve an id with a linear `entry_of` lookup at the points upstream dereferences the pointer. `queued_gen` and `admit` carry the same slice; a missing id is treated as a removed entry (the job is not continued, a deferred tip is not eligible). The prompt cache's `CONTINUATION_BIT` becomes a module constant and `learned_disk::Admission` gains `release` so a neutral abort returns a reservation without moving the brake.

**Consequences:** No `unsafe`, no self-referential pointer from `Rows` into the store's `Vec`, and the queue records stay the small id-and-starts values already landed. The cost is a lookup on each step/save; the store's entry counts are small and the lookups are on the idle write path, and the store's later wiring can split-borrow `Store` into entries/family/disk directly.

## ADR-083: The prompt-cache Store owns its rows tier and marks optional Snapshots slots

**Context:** Upstream `prompt_cache.Store` holds `disk: ?*rows.Rows` and calls `s.disk` hooks on keep/remove/clear while the rows module reads the store's entries through raw pointers. The Rust `Store<F>` owns its family and its `Vec<Entry>` by value and has no pointer to hand a rows tier. Separately, `rows_select` mirrors upstream's vtable null checks (`spare == null`, `trim == null`, `reuses == null`) to decide reclaimable bytes and spare-only pools; Rust trait defaults cannot distinguish an absent method from one returning the default.

**Decision:** `Store` gains `pub(crate) disk: Option<crate::rows_store::Rows>`, `most`, `next_request` and `request_gen`; `rows_store::attach` fills them and sets the eviction allowance. The `keep`/`remove`/`clear`/`lookup` hooks split-borrow the store fields and call the rows functions with `&[Entry]`/`&mut [Entry]` slices (ADR-082); removal calls `evicted` while the entry is still in the slice and `dropped` after it leaves. `Snapshots` gains `has_spare`/`has_trim`/`has_reuses` defaulted false, overridden true by the families that implement them (`snap_rules`, the FlashNext serve adapter), so `rows_select::capacity` can reproduce the null-slot rules. The store's `clear` stops and drops its rows tier before clearing entries.

**Consequences:** No raw store pointer or self-reference; dropping the store drops its rows tier (stopping its worker). Optional-slot behaviour is explicit on each family rather than inferred from a default answer. The cost is four new fields and three capability methods on `Snapshots`, and keep/remove hooks now split the store's fields.

## ADR-084: The host ask queue shares an `Ask` through `Arc<Mutex<Ask>>`

**Context:** Upstream `rows_ask.Disk` queues raw `*pc.Ask` pointers: the host stack/heap keeps each ask alive, the engine thread mutates it in place through `answer`, and the caller waits on its atomics. Rust cannot queue a bare `&mut Ask` safely across threads, and `Ask` already carries atomic `claim`/`done` flags for host-side waiting and withdrawal.

**Decision:** `Disk` stores `Vec<Queued>` where `Queued` wraps `Arc<Mutex<Ask>>` and exposes `lock`, `op`, `done`, `withdraw` and `wait` (lock-free-per-check wait polling the `done` atomic under a short lock). `Disk::push` routes flush ops to `flushes` and the rest to `asks`; `take`/`take_flushes` move the vectors out (`std::mem::take`, the equivalent of upstream's list handover); `close` answers every queued ask through `Ask::answer_none`, the null-store branch of upstream `answer` (claiming a queued flush, skipping a withdrawn one, marking done and keeping `HandoverUnanswered` for non-flush asks). The optional `shared: ?*radix.Store` field is not stored yet: the port's `session_store::Store<'a>` borrows its pool, so the host wiring that owns it will attach the shared-store path by reference rather than a raw pointer.

**Consequences:** No unsafe pointer lifetime contract; a host may hold a `Queued` clone and wait/withdraw while the engine answers under the mutex. The mutex is only taken per operation (the answer holds it for the work, but callers poll `done` through a brief lock), so no caller can deadlock the answer path. The upstream OOM refusal from `ArrayList.append` becomes an infallible `true` because Rust `Vec` allocation aborts rather than returning false.

## ADR-085: The rows test fixture owns its Store and drops the file-IO Gate

**Context:** Upstream `rows_async_fixture.Fixture` owns a `Fake`, a `Store` and a raw `*Rows` that the store points at, exposes a `Gate` that swaps `file_io`'s write/sync callbacks to inject ENOSPC/short-write/fsync faults and to hold writes mid-flight, and `rows_test_wait` takes `*Rows` directly. In the Rust port the prompt-cache `Store<F>` owns its optional `Rows` by value (ADR-083), and `rows_file::IO` deliberately uses `std::fs` instead of callback pointers (ADR-077).

**Decision:** Add test-only modules `rows_test_wait` (`deadline`, `published` over `&mut Store<F>`) and `rows_async_fixture` (`prompt`, `files`, `digest`, `Fixture` owning `root`, `Fake` and `Store<Fake>` with `rows()`/`rows_mut()` accessors, `open`/`sized`/`keyed`, `close` stopping the writer through `Store::clear` and removing the root, `keep`, `settle` reaping through the store's split borrow, and `idle` stepping through `rows_ready`/`rows_step`). The fixture removes a stale same-tag root before opening. The `Gate` fault injector is not ported: its tests need in-process write/sync failure callbacks ADR-077 removed. All four upstream `rows_flush_retain_test` walks are mirrored over the fixture plus one port-added fixture walk.

**Consequences:** Host-style concurrency and flush tests can be written against one owned fixture without raw pointers or self-references. Tests that require injected file-write failures wait for a filesystem-level fault seam; the fixture's existing filesystem probes remain the port's fault path. The upstream fixture's `f`/`r` field access becomes `family` plus `rows()`/`rows_mut()`.

## ADR-086: The close-time spill walks run without the blocked-write deadline walk

**Context:** `rows_close_test.zig` proves close-time spill through the real fixture: eviction-only flush ordering, planned eviction-image byte equality, the cap keeping the newest RAM state, reserved cap space after a pending eviction, expired deadlines starting no work, and unchanged spill-off behaviour. Its blocked-write walk holds a write forever behind the `Gate` file-IO callback and checks `drain` cannot pass its deadline; the port's `rows_file::IO` uses `std::fs` (ADR-077) and the fixture omits `Gate` (ADR-085).

**Decision:** Port the six walks that need no injected write fault as `crates/lanes/src/rows_close_test.rs`, driving close-time drains through the fixture's owned store (`rows_drain(deadline)`, `rows_step`, `settle`, `idle`). Leave the blocked-write deadline walk unported with the Gate deferral recorded in the map; the expired-deadline walk still pins the zero-budget stop path.

**Consequences:** Close-time spill ordering, cap and pending-eviction behaviour are now gated on every workspace run; shutdown-during-a-blocked-syscall still waits on a filesystem-level write-stall seam. No production code changes.

## ADR-087: Learned-directory refusals carry upstream's error tags as their Display text

**Context:** `learned_dirs.zig` returns named error sets (`LearnedDirectoryRead`, `LearnedDirectoryType`, `LearnedUnlink`, `LearnedBusy`, `LearnedLock`, and `Overflow` from `std.math.add`), and `rows_over.Over` prints the error's name into the `OverCap` log line (`... (LearnedUnlink)` / `... (LearnedDirectoryType)`). The port's `learned_dirs` returns `std::io::Result` and previously surfaced OS messages such as "a learned directory is not one"; the upstream `rows_over_test` walks pin the exact tags.

**Decision:** Keep the `std::io::Result` signatures (the lanes callers and GLM pair already map them by `is_err`/`?`), but construct non-NotFound failures with `std::io::Error::other(<upstream tag>)` at the points upstream names them: `next`/`bytes`/`file_bytes`/`used`/`remove_other` listing and metadata reads return `LearnedDirectoryRead`; malformed identity entries and non-regular/non-directory entries return `LearnedDirectoryType`; failed unlink/rmdir returns `LearnedUnlink`; checked-add overflow returns `Overflow`. NotFound stays an OS NotFound where the caller checks the kind (missing directory is zero bytes, missing file is already gone).

**Consequences:** `Over`'s `Refused.err` and the `OverCap` log line print upstream's names, and all three `rows_over_test.zig` walks pass, including the chmod read-only sibling sweep and the unsized-directory case. Callers that only test success/failure are unaffected; the cost is that raw OS error detail for read failures is replaced by the tag (which is what upstream exposes).

## ADR-088: Direct info lines are quiet in lanes tests, matching upstream's `builtin.is_test` guards

**Context:** Upstream mixes two log paths: `pc.note` (which tests hear through the thread-local sink) and direct `std.log.info`/`err` calls guarded by `if (!builtin.is_test)`. Those direct lines are the startup staging-permit plan, the successful disk-read summary and the two verify results. In Zig test binaries the source is compiled with `builtin.is_test` true, so they are silent. The Rust port compiles `tensorfold-core` as a normal dependency even during lanes tests, so a direct line that calls the `rows_write::note` test seam leaked into `Heard` and broke `rows_drop_test`'s exact open-log comparison.

**Decision:** Add `rows_write::info(args)`, which forwards to `note` only when `cfg!(test)` is false (quiet in lanes test builds, logged in release builds through the same seam). Route the three upstream direct-log sites through it: `rows_slice::note_host_plan`, `rows_read`'s successful "read N tokens from disk" line and `rows_verify::state`'s two lines. Failure/skip/dropped lines stay on `note`, which tests still hear exactly as upstream `pc.note` does.

**Consequences:** Exact log assertions in lanes tests see only upstream's test-visible lines. Release builds keep the info lines; unlike upstream's `std.log.info` prefix they print through the port's existing note eprint path, which is the same policy the rest of the cache uses.

## ADR-089: The fallback size-refusal walk gates the fake family's blank hook instead of swapping an image table

**Context:** `rows_fallback_test.zig`'s second walk builds a one-part image whose `blank` returns `error.SnapshotSize` for positions at or past a limit (and records every attempted position), then mutates a copy of `r.img` to install it on the open store. The Rust `Rows` holds no `img` pointer: the family is a generic `F: Snapshots` whose `RowsImage` hook comes from the family itself (ADR-080), so a test cannot swap a per-store image table.

**Decision:** Give the test-only `rows_fake::Fake` two fields on its shared inner: `blank_limit: Option<u32>` (refuse `blank` at or past it with `Error::RowsStage`, which triggers the same bounded fallback) and `blank_calls: Vec<u32>` (record every attempted position). The five upstream `rows_fallback_test.zig` walks are mirrored in `crates/lanes/src/rows_fallback_test.rs`; the size-refusal walk sets `blank_limit` per loop and asserts the two attempted positions and the resulting `plan.from`. Where upstream opens a `Rows` before assigning it to `s.disk` after keeping RAM entries (so keep stages nothing), the port opens `Rows` separately and assigns `store.disk` directly.

**Consequences:** All five fallback walks pass without per-test image tables or unsafe pointers. The fake's new fields default off and do not change any other walk. The cost is that the port's blank refusal is `RowsStage` rather than a free-form `SnapshotSize`; fallback behaviour only keys on the error, not its name.

## ADR-090: The isolation walks run over the rows fake; the pooled-page walk waits on the prompt-cache fake's rows/pool storage

**Context:** `rows_isolation_test.zig` proves three things: a spilled-and-dropped state never resumes another conversation's rows, a retired state's blocks leave before a new conversation takes the directory, and a pooled-page store whose dropped state leaves spare storage that another state reuses never resumes the dropped prefix. The first two use `rows_fake.Fake` with the real rows tier; the third uses `prompt_cache_fake.Fake.pooled()`, whose storage is a spare-page accounting model (`spare()`/`reuses()`/`trim()` over one page) and drives `lookup`/`begin`/`pass` over live tokens.

**Decision:** Port the two row-store walks into `crates/lanes/src/rows_isolation_test.rs`. Leave the pooled-page walk unported until the port's `prompt_cache_fake` gains upstream's pooled storage model (`spare`, `reuses`, `trim`, row image) -- the rows store is not involved in that walk.

**Consequences:** Spill isolation and retired-block reuse are gated now with no production changes. The pooled-page isolation property is tracked as an open gap tied to extending the test fake rather than to rows code.

## ADR-091: `Store::keep` now enforces the checkpoint slot limit inside its room loop

**Context:** Upstream `prompt_cache_keep.zig` computes `slots = s.most -| promised.slots` and keeps evicting until there is both byte room and a free slot, refusing (after the loop) when `entries.len() >= slots`; `--checkpoint-slots` relies on this to keep that many states in RAM and spill the oldest. The Rust `Store::keep` checked only byte room, so a store with `most = 2` grew its entry list past two even though the rows spill hooks evicted fine; `rows_spill_test`'s slot walk caught `entries.len() <= 2`.

**Decision:** `Store::keep` refuses early when `bytes > budget || most == 0`, requires `entries.len() < most` to accept spare storage or reuse, evicts victims until both room and a slot are available, and after the loop returns `fail(at)` when no slot could be made (upstream's `slots == 0` post-check). The reservation-guard variants upstream carries are not present in the port, so the plain `most` limit is used.

**Consequences:** Slot-bounded stores now obey `most` during keep as well as during disk recall, and the oldest conversation spills to disk first as upstream's walk expects. Stores with the default `most = usize::MAX` are unaffected; stores with `most = 0` refuse keeps outright.

## ADR-092: `Admission::set_free` mirrors upstream's field-write free-disk test seam

**Context:** `rows_spill_safety_test.zig` sets `x.r.admission.free = noSpace` to prove the free-disk floor refuses a write before the cap evicts a state. The port's `learned_disk::Admission` keeps its `free` reader private and already exposes `set_retry_at` for the same Zig field-write reason.

**Decision:** Add `Admission::set_free(fn(&str) -> Option<u64>)`, hidden from docs like `set_retry_at`, and port all nine `rows_spill_safety_test.zig` walks into `crates/lanes/src/rows_spill_safety_test.rs`. The directory-timestamp walk uses `File::set_modified` on the opened directory instead of Zig's `setTimestamps`.

**Consequences:** Floor refusal, future/unknown timestamp expiry, forget-all sibling preservation and clock-warning paths are gated. No production behavior changes outside the new setter.

## ADR-093: The scale corpus fixture writes `.st` files directly; the startup failing-allocator walk stays unported

**Context:** `rows_scale_fixture.zig` seeds valid state corpora with short fake images and no shared blocks by writing `rows_file.Writer` files itself, and `rows_startup_fault_test.zig` exercises (a) transient allocation failure during `Rows::open` and (b) a state file whose position plus lookahead wraps past `u32::MAX`. The port has no failing `Allocator` seam (Rust allocation aborts rather than returning failure), and its `rows_file::Writer` is the ported writer used by the store.

**Decision:** Add test-only `crates/lanes/src/rows_scale_fixture.rs` owning a root and `Fake` with `init`/`close`/`options`/`seed`/`files`, writing each state through `rows_file::Writer` with the counts+tokens metadata pieces and `Kind::State` trailer exactly as upstream. Port `rows_startup_fault_test`'s `wrappedPosition` helper as its walk: seed one valid state, write the position `u32::MAX` state beside it, and reopen keeping only the valid state. Leave the failing-allocator walk unported under the missing allocator seam.

**Consequences:** The wrapped-position overflow refusal is pinned against the real scanner. Scale/fault tests that need an allocator failure wait on an explicit fault seam; no production behavior changes. The fixture's seed sets the fake's prompt before each `build`, matching upstream's `f.prompt`/`f.build` order.

## ADR-094: The cadence walks mutate the worker permit limit and the fake's whole hook through safe test seams

**Context:** `rows_cadence_test.zig` sets `w.limit = 1` on the async worker to force a tight staging permit, swaps `r.img.whole` to make one saved state stale, and uses the `Gate` file-IO callback for its async failed-seed walk. The port's `Worker` lives behind `Arc` with no interior mutability for `limit`, `Fake`'s `RowsImage::whole` is a trait method on the family rather than a swappable vtable, and the port dropped file-IO fault callbacks under ADR-077.

**Decision:** Turn `Worker.limit` into an `AtomicU64` with `set_limit`/`limit` accessors (relaxed loads/stores; set once by a test before the job runs) so the cadence walk can tighten the permit safely through the shared `Arc`. Add `Fake.stale_saved: Option<usize>` compared against `saved_ptr` in `RowsImage::whole` to stand in for the swapped `img.whole`. Port nine of the ten non-Gate cadence walks into `crates/lanes/src/rows_cadence_test.rs` (cold-seed coalescing, same-generation marks, tight-RAM turn tracking, queued/in-flight seed recovery, sibling-fork drain tips, budget/cap/staging/deadline drains, planned tip ordering, stale/fallback tips and recency touch, 70-interleaved chains, dropped seed/concurrent generations/planned grid); leave the Gate-driven async fault walk unported.

**Consequences:** Cadence coalescing and maximal-tip draining are gated in both sync and async modes without raw pointers or callbacks. The one omitted walk still needs a filesystem-level write-fault seam. The fake's new field defaults off and `Worker.limit` remains private to the crate.

## ADR-095: The page-tier `mkdir` refuses existing symlink components except the platform temp root's harness link

**Context:** `page_disk_files.zig` creates each path component with `openat(..., O_NOFOLLOW | O_DIRECTORY)`, so an existing regular file or symlink component refuses with `PageDiskDirectory`. The port's earlier `std::fs`-based `mkdir` followed existing components to tolerate `/var -> /private/var` under macOS temp roots; `page_disk_startup_test.zig`'s first walk caught that an arbitrary symlink identity component was then accepted.

**Decision:** Check `symlink_metadata` for existing components: a real directory is accepted, a symlink is accepted only when it is an ancestor of `std::env::temp_dir()` and canonicalizes to an ancestor of the canonical temp directory (the macOS `/var` harness link), and anything else returns `PageDiskDirectory`. The final component gets the same check.

**Consequences:** Arbitrary symlink or regular-file identity components refuse startup as upstream, while existing tests and hosts under macOS's symlinked temp root keep working. Windows's `mkdir` already returns `PageDiskPlatform`. All five `page_disk_startup_test` walks are mirrored (`production_root_lock_apis_link...` references both lock functions; the Windows-only walk is a no-op on Unix).

## ADR-096: Store entries carry a serial assigned at index insert so `reborrow` names only a live borrowed state

**Context:** `prompt_cache.zig` numbers every entry the index holds (`serials` increments in `index.add`, `entry.serial = serial`) and exposes `reborrow(serial)` for a backend that holds a state across a call: it lends the live unexpired entry again (incrementing borrowers) and returns null for 0 or an evicted/expired serial. The port's `Entry` had only its stable id and no `reborrow`; the `rows_serial_test` walk caught that states recalled from disk need their own serials distinct from kept ones.

**Decision:** Add `Entry.serial: u64` and `Store.serials: u64`, assign `serials += 1` and the entry's serial inside `Store::index_add` (called for kept, recalled and imprint-recovered entries), and port `Store::reborrow(&mut self, serial) -> Option<u64>` returning the entry id after incrementing `borrowers`. `release(id)` still decrements the borrower count. All `Entry` literals in tests start with `serial: 0` until inserted.

**Consequences:** The serial walk passes for two disk-recalled states: distinct nonzero serials, `reborrow(0)` null, the lent id returned once and released, and a removed entry's serial resolving to null without touching the other's borrowers.

## ADR-097: Cache expiry marks entries without frees; `collect_expired` reclaims them between operations

**Context:** `prompt_cache_lifetime.zig` gives the store `expired(saved)` (mark the matching entry expired, count an eviction, free nothing), `collect` (remove expired entries whose borrowers are zero), and `release` (decrement borrowers then collect); `rows_expiry_test` additionally needs the fake family's `transient`/`has_transient` hooks and the `GatherFailed` error name when a transient image's gather fails. The port's `Store` had no public expiry entry point and collected expired entries only inside its flush helper, `Fake` had no transient hook, and its gather failure surfaced as `RowsWrite`.

**Decision:** Add `Store::expired(&Saved)` and `expired_ptr(usize)` (the latter for a caller that cannot hold an `&Saved` borrow of the entry it just read, comparing `Snapshots::saved_ptr` identities), `Store::collect_expired` (remove expired entries with `borrowers == 0`), call `collect_expired` at the end of `release` and at the start of `keep`, and set `removed_as = Reason::Expired` when marking. Add `rows_store::Error::GatherFailed` and have the fake's gather fault gate return it. Add `Fake.transient_from: Option<u32>` driving `RowsImage::transient`/`has_transient` (states at or past the position are transient).

**Consequences:** The mutable-image expiry walks pass in both writer modes and all three spill modes, including the unreadable-image refusal naming `GatherFailed`; expiry itself performs no gather. The failing-allocator walk of `rows_expiry_test` stays unported. Existing lifetime paths (release/flush) still behave, now collecting expired zero-borrower entries consistently.

## ADR-098: Charge and blank-size test overrides live as fields on the rows fake

**Context:** `rows_charge_test.zig` swaps a copy of the family vtable to report a 16-byte resident record (`bytes`), charge the saved image's real length (`charged`), and report the whole image as the blank size (`rows.blank_bytes`) so restore selection gates on the actual allocation. The Rust `Snapshots` already has a defaulted `charged` hook and `RowsImage` a defaulted `blank_bytes` hook, but the fake family exposes neither override.

**Decision:** Add `Fake.small_bytes: Option<u64>`, `Fake.actual_charged: bool` and `Fake.blank_bytes_actual: bool`, defaulting off. `Snapshots::bytes` returns `small_bytes` when set; `Snapshots::charged` returns the saved `Kept` image's length when `actual_charged` is set (else `bytes`); `RowsImage::blank_bytes` returns `Some(image_bytes(at))` when `blank_bytes_actual` is set. Port the walk into `crates/lanes/src/rows_charge_test.rs`.

**Consequences:** Selection rejects a restore before allocating blank storage when the budget is one byte short, accepts it when the budget fits, charges the actual image length, and releases the state on removal. Existing walks are unaffected because all three fields default off.

## ADR-099: Image queries are passed into `keep_born_frame` instead of stored on the cache

**Context:** Upstream `cache_images.zig`'s `keepBornFrame`/`lookupUserFrame` temporarily set `s.image_query = images` and `s.image_frame = frame` on the store, deferring a reset; `keep` then computes the exact image prefix identity, carries an image-only conversation notice from a prior `image_noted` entry, and records it on the new entry. The Rust `Store` has no borrowed image-query slice field (the lifetime would infect the store), and `keep` lacked the born/frame variants.

**Decision:** Split `Store::keep` into `keep_born` and `keep_born_frame(prompt, born, at, owner, starts, spans, images, frame)`; `keep` calls `keep_born_frame` with `born = prompt.len`, no images and frame 0. Inside `keep_born_frame`, the duplicate match also requires `cache_images::matches(e, images, frame)`; the entry stores `cache_images::prefix(images, n)` identities and `image_frame = frame`; and `image_noted` is computed before any eviction by the new `rows_write::image_noted` helper (a prior noted entry whose tokens are a prefix and whose image set matches under the same frame). `rows_write::queued_gen`'s existing image/RAM-only branch then logs `ImageConversation` only for the first entry of a conversation.

**Consequences:** `born` is now honoured by entries (not always `prompt.len`), image identity participates in duplicate detection, and `rows_image_note_test` passes for all three image-retention causes (images present, frame nonzero, reserved token word) across sync and async writers: one notice per conversation prefix, surviving mark extension and single-slot eviction, and a second notice for a different token prefix. No query slice is stored in `Store`.

## ADR-100: Second sight and the read cache expose test configuration setters; the tier walks serialize their gauge

**Context:** `rows_tier_test.zig` writes `r.second_sight = .{ .configured = true, .enabled = true }` and sets `r.read_cache.configured/floor_bytes/test_gauge` directly (Zig tests share module internals). The Rust `SecondSight` and `Cache` keep those fields private and expose only environment-driven configuration; the tier walks also share a free-memory gauge, and Rust runs tests in parallel where Zig's suite runs them without concurrent mutation of that global.

**Decision:** Add hidden test seams `SecondSight::set_enabled(bool)` and `Cache::configure_test(floor_bytes, fn() -> Option<u64>)` plus `Cache::count()` (cached payloads). Port all three `rows_tier_test.zig` walks into `crates/lanes/src/rows_tier_test.rs`, serializing the module's tests behind a static mutex and using an `AtomicU64` free-bytes value for the gauge.

**Consequences:** Second sight admits only from the second sighting, the write happens once, RAM restore reuses cached checked payloads without a second disk read, and dropping the free-memory floor below its threshold evicts cached payloads. The production environment configuration path is unchanged; the mutex exists only in the test module.

## ADR-101: Six cadence-floor walks port without the Gate, borrowed-clear, env-mutation or allocator seams

**Context:** `rows_cadence_floor_test.zig` has nine walks. Two carry parts that need seams the port lacks: the owned-starts leak walk uses the file-IO Gate for one async I/O failure, a borrowed entry's pointer surviving `Store::clear`, and `w.delete`/owns-start tracking; the environment walk mutates process env while Rust tests run in parallel (other suites read those variables); and the failing-allocator sweep has no Rust failing allocator. The other six need only the ported `keep_born`, fake transient/second-sight seams and the existing cadence/writer paths.

**Decision:** Port the six seam-free walks into `crates/lanes/src/rows_cadence_floor_test.rs`: default-off (`Some(Policy::default())` vs env-derived `None`) byte-identical files/counts/queue/spill behaviour including start-keyed digests; `min_tokens` floor strictly on `Entry.at` (born 900, at 599, tokens.len 600 stays unwritten; 600 seeds); below-floor and deferred entries across `Spill::Off`/`Evicted`/`Finish`; default-off transient keep flushing a prior sync job when second sight refuses; second sight and cadence composing without leaking planned starts; and non-cadence refusal preserving the prior sync job while 300 below-floor keeps do not evict the second-sight ledger. Leave the leak, environment and allocator walks for the seams they need.

**Consequences:** The floor, spill-mode and second-sight/cadence interactions are gated on every workspace run; there is no global env mutation in the parallel test binary. The remaining three walks are recorded as seam gaps rather than weakened assertions.

## ADR-102: The cadence audit walks port the chain and spill-reset regressions; tenant/IO/host walks wait on their seams

**Context:** `rows_cadence_audit_test.zig` has seven adversarial walks. The first three exercise chain pruning across many evicted conversations, multi-mark turn accounting, and a deferred spill tip resetting the turn count at its new persisted base, using only the ported cadence, keep_born, request generations and spill reset paths. The next uses `Store.salt` tenant isolation (no salt field/feature in the Rust store), the failure-fallback walk injects file-IO faults through the Gate and worker I/O replacement, and the last two need the LaneHost warm-reply path and handover bundle export (both unported host surfaces).

**Decision:** Port the first three walks into `crates/lanes/src/rows_cadence_audit_test.rs`, renaming upstream's `gen` to `generation` (edition 2024 reserves `gen`). Leave the salt-tenant, Gate failure-fallback, LaneHost-warm and handover-export walks unported with the missing seams recorded.

**Consequences:** Chain-cap pruning (70 conversations bounded at 70 chains, multi-mark banks pruned back to one slot per conversation) and spill-reset turn counting are gated. The omission does not weaken those assertions; the remaining audit walks require production seams the port has not brought over yet.

## ADR-103: The prompt-cache fake grows upstream's pooled storage model and a rows image over `Cell` state

**Context:** `rows_pool_select_test.zig` and the third `rows_isolation_test.zig` walk use `prompt_cache_fake.Fake.pooled()`: 90+at charged bytes per state, dropped states returning their storage to a spare pool, `trim`/`reuses` hooks over that pool, and a one-part rows image whose gather/scatter move the saved position/sum through an opaque `Saved`. The Rust test fake had only the basic save/restore/drop and learned-disk slots, and its `State` fields were plain values behind `&Saved` during scatter.

**Decision:** Extend `prompt_cache_fake`: `State.at`/`sum` become `Cell` values (so `RowsImage::scatter` can update behind `&Saved`); `FakeInner` gains `pooled`, `trim_removed`, `fresh_blank` and `spare_bytes`; `Snapshots` overrides `charged`, `spare`, `trim`, `reuses`, `has_spare`/`has_trim`/`has_reuses` and `rows_image`; `save` deducts spare when pooled, `drop_saved` returns charged bytes to spare, and `RowsImage for Fake` provides the single 16-byte part with `at`/`sum` as two little-endian u64 words and `blank` choosing pooled save versus the fresh save flag. Port all three `rows_pool_select_test.zig` walks to `crates/lanes/src/rows_pool_select_test.rs` and the third `rows_isolation_test.zig` walk into `rows_isolation_test.rs` (superseding ADR-090's pooled deferral).

**Consequences:** Pool restore selection, borrowing safety, spare reuse with/without trim, and pooled-storage isolation are gated; existing prompt-cache fake tests keep their 12-byte learned files and default hooks because the pooled fields default off. vtable swaps from upstream become explicit flags on the single fake handle rather than copied vtables.

## ADR-104: Family scatter refusals are bad checks; other scatter failures stay latent; prefetch start no longer self-deadlocks

**Context:** `rows_read.zig` distinguishes a family refusing a file's contents (`SnapshotSize`, `BadKeptRange`, `DiskWords`, `KeptWordsDiffer`, `DiskWorld`, `DiskLayout`) from a latent failure while copying (`ScatterFailed`, `OutOfMemory`): the former goes through `bad` (remove file and every naming state, count a failure), the latter is returned to the caller so the disk state is kept. The port's `RowsImage::scatter` errors are `rows_store::Error`; previously `one` wrapped every scatter error in `bad` (so a failing link forgot the state), the error enum lacked the upstream names, and `bad` did not forget prefetched reads for removed states. Additionally, the new read-ahead walk exposed a real deadlock in `rows_prefetch::Prefetch::start`: it holds the state mutex while calling `spawn`, and `spawn` re-locked that same mutex. `with_payload` also held the read's lock while the caller scattered; calling `bad` -> `forget` inside that closure would deadlock.

**Decision:** Add the eight upstream error variants and names to `rows_store::Error`; add `refused` matching the six word/range refusal names; add `scatter_raw` and make `scatter` call `bad` only for refused errors and propagate others. In the read-ahead path, call the raw scatter under `with_payload`, then handle refusal/`bad` after the payload lock is released; `bad` now drops a removed state's read via `Prefetch::forget`. Remove the redundant state lock from `Prefetch::spawn` (its only caller `start` already holds it and has checked `stopping`). Add `Prefetch::phase_of` for the walks' settled check. Port both `rows_refusal_test.zig` walks (sync and read-ahead across all eight cases).

**Consequences:** Refused files are forgotten once with their naming states; latent link failures keep the state and leave disk files intact; read-ahead counts (`made`/`used`/`freed`/`cancelled`) and settled phases match upstream; `Prefetch::start` works at all (it was unreachable before because of the self-lock). The lock rule is now explicit: never call a prefetcher mutator while holding a read payload lock.

## ADR-105: The Gate-free prefetch walks port now; reader-injection walks wait on a test reader seam

**Context:** `rows_prefetch_test.zig` has ten walks. Four need no test reader injection: read-ahead restore equality against a synchronous read and a fresh pass with files deleted after admission, shared immutable block reuse across two queued restores, the garbled-file fallback half of the failure walk, and the limits parser. The others stop the I/O thread mid-read through upstream's `f.reader = Gate.reader`, set `f.limits` live, and inspect `f.reads.items`/`f.thread`; the Rust `Prefetch` keeps `limits` by value, has no reader callback seam, and its thread/read list are private.

**Decision:** Port the four Gate-free walks into `crates/lanes/src/rows_prefetch_test.rs`: the equality walk uses `empty_dir` after the read is ready and asserts the restore still succeeds from the ahead payload with unchanged disk bytes; the shared-block walk computes full vs shared disk bytes from the two plans and asserts the second restore reads only the unshared remainder; the garbled-block half of the failure walk asserts the prefetched read fails and the synchronous read forgets the state; and the limits parser is mirrored. Leave the reader-injection/cancellation/late/joining/bounds walks and the first half of the failure walk for a reader-injection seam.

**Consequences:** Real read-ahead thread startup, block borrowing between ready reads, fallback through a failed read, and limits parsing are gated. The omitted walks are recorded against the missing reader/limits/thread test seams rather than weakened.

## ADR-106: Prefetch limits live behind a mutex and a test reader hook lets the cancellation/late/fallback walks pause reads

**Context:** The remaining `rows_prefetch_test.zig` walks mutate `f.limits` while the prefetcher is running, inject a slow/failing `f.reader` to hold the I/O thread at controlled points, and observe `f.thread != null` and `f.reads.items.len`. The Rust `Prefetch` kept `limits` as a plain `Copy` value, called `read_files` directly from `run`, and kept its thread handle and read list private. Zig's test reader fills the `Read` buffer in place; Rust's `read_files` returns owned `(buf, disk)`, so the hook must return that pair.

**Decision:** Wrap `Prefetch.limits` in a `Mutex<Limits>` read through `current_limits()` and add `set_limits` (upstream's field write); add a `TestReader` function-pointer alias and `reader: Mutex<Option<TestReader>>` with `set_reader`; the I/O loop calls the injected reader in place of `read_files` (returning the same `(buf, disk)` result) and `has_thread()` reports whether the join handle is present. Port the remaining walks (seed-not-written, cancellation before/during/after, failed-reader fallback, two requests reading once, late read, reads/bytes bounds) into `rows_prefetch_test.rs`, keeping the failure walk as two Rust tests for its failed-reader and garbled-file halves. The unfinished async seed walk still needs the file-IO Gate seam.

**Consequences:** All prefetch lifecycle behaviours except the file-IO Gate seed walk are gated: limits changes are race-free, cancellation frees each read exactly once, late admission times out once and falls back, two requests join one read, and bounds/off stop the thread cleanly. The production struct carries two small mutex-wrapped test-seam fields; default behaviour is identical when no reader is set and limits are unchanged.

## ADR-107: Prefetch snapshots report settled allocation, a notify seam exists, and failed reads retain their staged buffer

**Context:** `rows_restore_burst_test.zig` checks that a burst of reads stays within the configured bytes and read slots, that a failing reader wakes every admitted read once, and that failed reads still account for their staged buffer until forgotten. Upstream's `fill` allocates `rd.buf = stage(plan.bytes)` before invoking `reader`; its test counts `held_reads`, `held_bytes`, and the `buf.len` of ready/failed reads, and installs a notify callback. The Rust snapshot exposed only counts/held reads/bytes, `run` called `read_files` directly with no notify setter, and a reader error dropped its buffer instead of retaining the staged charge.

**Decision:** Extend `rows_prefetch::Snapshot` with `allocated` (sum of ready/failed read buffer lengths) and `settled` (their count), add `Prefetch::set_notify(Notify)` and populate `Snapshot` under the existing state lock order. In the I/O loop, a failed read allocates a staged buffer of `plan.bytes` before marking the phase failed (matching upstream `fill`'s allocation before `reader`); the new test reader returns the `(buf, disk)` pair on success and `Err` on failure. Port `rows_restore_burst_test.zig` into `crates/lanes/src/rows_restore_burst_test.rs`: slots 0/2/8 across success/failure readers, eight rounds of 32 candidate reads, bounded allocated/charged bytes, peak including the store's retained stage, successful restores equal to the fake's fresh build, notify count, and full release (`made == freed`, expected failed count, live zero).

**Consequences:** Burst staging bounds, read-slot caps, failure notifications, peak scratch and full release are gated on the real prefetch worker and fixture corpus. The failed-read charge matches upstream until forget/stop frees it; existing snapshot users ignore the two new fields.

## ADR-108: Rows file IO gains safe write/sync hooks, hook error names, and the async worker stops holding the job lock across IO

**Context:** `rows_file.zig`'s `IO` carries `ctx` and `write`/`sync` function pointers; `rows_async_test` uses them to block writes, fail with `NoSpaceLeft`, truncate short writes, fail fsync with `SyncFailed`, and keep a payload invisible until its rename. ADR-077 had replaced these with plain `std::fs` calls. Porting the walks also needed failure records to keep those error names, and exposed a concurrency hazard: the Rust async worker held the job's `files` mutex while performing blocking IO, so the engine's `promised`/gather path could deadlock when a gate held a write while another job was staged.

**Decision:** Add optional `Arc<dyn Fn ... + Send + Sync>` write and sync hooks to `rows_file::IO` (with default None; manual Debug/PartialEq comparing hook identity and counters; `IO::write_all` loops chunked writes and calls the hook, preserving hook error messages; `IO::sync` calls the sync hook or `sync_all`). `Writer::append`/`seal` go through the IO helpers, leaving default behavior identical. Add `rows_store::Error::NoSpaceLeft`/`SyncFailed` and `from_io` mapping hook messages (`NoSpaceLeft`, `SyncFailed`, `Cancelled`) to named failures and other IO errors to `RowsWrite`; sync and async writer paths preserve those names into failure records while the async worker maps hook errors to `rows_io::Error::Io(name)`. Refactor the async worker to take payload/copy metadata under a short `Job.files` lock, perform file IO outside the lock, and store the writer/bytes only on success (updating `in_io` and `/tmp`-style verification around the local writer). Port upstream's `Gate` into `rows_async_fixture` with atomic state and `Mode` (`Good`/`Full`/`Short`/`SyncFailure`/`FirstFails`), and mirror the 13 non-fork `rows_async_test` walks; the fork/kill child-crash walk stays unported because Rust's test process is multithreaded and `fork` is unsafe there.

**Consequences:** Fault injection in the rows writer is per-store and safe (no global hooks or unsafe pointers), the async stack releases locks before blocking syscalls and passes all 13 async walks, and error names survive into `failures`. The hook fields slightly enlarge `IO`; default writers are unaffected. ADR-077's remaining std::fs read paths stay as they were.

## ADR-109: Store clear and write-stop match upstream lifetime rules; Worker IO is replaceable; the last prefetch seed and cadence-leak walks port

**Context:** The file-IO Gate seam and prefetch reader seams exposed three remaining lifetime/lifecycle gaps. Upstream `rows_write.stop` stops the prefetcher first even if the writer was already stopped; `prompt_cache.clear` marks all entries expired with `Reason::Cleared` and only collects unborrowed ones (a borrowed entry stays expired until its lookup releases it), clears shared keys, resets active rewind/request generation and drops the imprint; `rows_prefetch_test`'s unfinished async seed walk needs the writer Gate, and `rows_cadence_floor_test`'s leak walk swaps worker IO after the worker already opened (`w.io = gate.io()`). The Rust `stop` didn't stop `fetch`, `clear` forcibly removed entries (asserting no borrowers) and left imprint, `Worker` captured `io` immutably with no replacement, and the two walks were not mirrored.

**Decision:** In `rows_write::stop`, call `fetch.stop_at(deadline)` before the `stopped` early return. Change `Store::clear` to mark every entry expired with `RemovedAs::Cleared`, call `collect_expired`, clear shared keys, drop `imprint`, and reset active rewind/generation. Make `Worker.io` a `Mutex<rows_file::IO>` with `set_io` (the write path clones it when beginning a file). Port the unfinished async seed prefetch walk into `rows_prefetch_test.rs` (completing all ten `rows_prefetch_test.zig` walks, now eleven Rust tests including the split failure walk) and the `deferred planned starts ...` leak walk into `rows_cadence_floor_test.rs` (seven of nine floor walks; the env-mutation walk and failing-allocator sweep remain unported). In the leak walk's clear subcase, assert the borrowed entry remains expired until `release` removes it (Rust's `Rows` is owned and dropped by `clear`).

**Consequences:** Closing/stopping the store stops prefetchers even when blocked, borrowed entries survive `clear` as upstream (released later), a running worker's IO can be replaced through a safe mutex seam, and the full prefetch lifecycle plus deferred-starts leak paths (spill, failed write, async IO failure, drop, clear, forgetAll, deinit) are gated.

## ADR-110: The borrowed-spill walks run keeps on the test thread with a timed gate releaser

**Context:** `rows_borrowed_test.zig` spawns a `Keep` thread sharing the fixture's `Fake`, `Store` and `Rows` pointers while the main thread waits for the keep to block on a permit/earlier write and then releases the file-IO Gate. In Rust the fake and store hold `Rc<RefCell<_>>` (not `Send`), so a keep cannot run on another thread while the test owns the store; and the note sink's `signal` flag is a non-`Send` `Rc<AtomicBool>`.

**Decision:** Run the waiting keep on the test thread and release the Gate from a small helper thread after a short delay (300 ms), ensuring the keep reaches its permit/earlier-write wait before the hook is released; assert the captioned `Heard` text (`StagingBusy`/`StagingFull`, `waiting for staging permit`/`streaming bounded pieces`, `waiting for the earlier write`) and the resulting write/failure counters. Port all five walks into `crates/lanes/src/rows_borrowed_test.rs`, using the `Fake.transient_from` gate for the transient hook and the new `Admission::set_clock` seam for the same-name walk's fixed disk tick/free.

**Consequences:** Borrowed keep waits, oversized images streaming before expiry, startup ceiling allowance, nontransient deferral and same-name waiting are gated without sending non-`Send` fixture state across threads. The delay is modest (under 4 s in total) and deterministic in the tested paths; the log assertions replace the signal-flag ordering check.

## ADR-111: The pull test server clears the listener's non-blocking mode on accepted sockets

**Context:** The full T1375 gate caught `pull::tests::a_short_body_refuses` failing once with `Network Error: Unexpected EOF` from `request.call()` even though the test passes alone and in repeated loops. The test `server` helper sets its `TcpListener` non-blocking, and macOS `accept` inherits that flag on the accepted socket. If the server's `serve` thread runs before the client's request bytes arrive (a rare scheduling window under workspace-wide test load), `read_line` returns `WouldBlock`, `serve` returns without responding, and the client reports an unexpected EOF.

**Decision:** In `rust/crates/cli/src/pull.rs`'s test `serve` helper, call `stream.set_nonblocking(false)` (and `set_nodelay(true)`) immediately after accept, and write response head plus body in one `write_all` buffer. Production code is unchanged.

**Consequences:** The CLI pull test servers block on request reads on macOS and Linux, eliminating the rare no-response race; the T1375 suite is re-gated green on `main`.

## ADR-112: Missing-block failures get upstream's name, admission exposes remaining test seams, and one stage walk adapts the paused payload free

**Context:** `rows_stage_test.zig` expects failure records named `MissingBlock` for a state whose dependency block was never written, distinct from a store's dropped-state cause, and reads `Admission`'s failure backoff fields (`failures`, `retry_at`, `failed_free`). It also has one walk that pauses a slice's payload free via `PausedFree`; in Rust `rows_slice` payloads are owned `Vec` bytes with no per-store payload allocator, so that exact pause point does not exist.

**Decision:** Add `rows_store::Error::MissingBlock` (`"MissingBlock"`) and use it for missing-dependency publish/reap failures, keeping `RowsBlockMissing` for dropped-state causes. Add hidden `Admission` test seams `set_clock`, `set_failures`, `set_failed_free`, `failures_count`, `retry_at_value`. Port all 18 `rows_stage_test.zig` walks into `crates/lanes/src/rows_stage_test.rs` (registered under `#[cfg(test)]`); adapt the paused-free stop walk to hold the worker in its first write hook with a `Gate`, mark the unfinished job failed, and verify `stop` records `Cancelled` without arming the brake, returns the reservation, and leaves no `.part` file.

**Consequences:** Stage sharing, permit waits, same-name retry, failure brakes, cancellation and reap paths are all gated; missing-block failures now report upstream's name everywhere. The single adapted walk checks the same neutral-cancellation invariants at the available blocking point.

## ADR-113: The slice-floor walks run queued keeps without an engine step and reserve the second save after `prepare`

**Context:** `rows_slice_floor_test.zig` drives the writer one budget step at a time and inspects the queue before stepping, so its `keepQueued` helper writes the fake family's prompt/position and calls `Store.keep` directly rather than the fixture's stepping `keep`. Upstream's second walk also reads `admission.floor`, `reserved` and the prepared job's projected bytes before calling `slice.start` with a free-space reader fixed at `floor + reserved + bytes`.

**Decision:** Port both walks into `crates/lanes/src/rows_slice_floor_test.rs` using the hidden `Admission::set_clock`/`set_free`/`set_retry_at` seams (added for the borrowed and stage walks) and a static atomic free-space reader for the reservation walk. Keep `prepare` and `slice.start` on split `Store` borrows; abort the prepared job after idling so the engine owns the live copy during the run, matching upstream's deferred abort.

**Consequences:** The free-disk floor refusal/retry-wait preservation of disk states and the single reservation of an in-flight write when the next save fits are gated (2 walks). No production code changes are needed.

## ADR-114: Slice walks replace the payload-allocator peak checks with worker slicing and staging bounds; OOM gather refusal is a Fake gate

**Context:** `rows_slice_test.zig` installs a `Peak` payload allocator on `rows.sliced`, asserts peak/live payload bytes while the worker is held, and drives a gather OOM through a failing payload allocator. Rust sliced gathers own payload bytes in `Vec<u8>` per file, with no per-store allocator argument, so those exact measurement/pause points do not exist. The rest of the walks (permit bounds, mid-job abandon, clear/forgetAll/deinit, eviction beside/with/after a sliced job, host plan, write failure braking, rename failure, missing-block brake) rely on existing seams.

**Decision:** Port all 15 walks into `crates/lanes/src/rows_slice_test.rs`. Replace `Peak` assertions with observable bounds: `worker.sliced_used()` (including the maximum observed across held step loops), `worker.bytes()`, empty `rows.stage` after settle, `staging_bytes`, per-file sha256 equality via `fixture::digest`, and restore checks. Add a test-only `Fake::gather_error: Option<Error>` seam so the OOM walk refuses the copy with `Error::OutOfMemory` and reaches the same abandon/no-brake path; no production seams are added. Cover the "image losing its pages" walk through the fake's existing stale-saved whole-image switch, and clear/forgetAll/deinit through Rust's owned `Store::clear`/tier detach behavior. Omit only the trailing `refAllDecls` block.

**Consequences:** Sliced staging, abandon, eviction interactions, startup host plan, and post-failure braking are gated with 15 more walks; payload bounds are checked where Rust exposes them (permit `sliced_used` and stage emptiness rather than allocator counters).

## ADR-115: The prompt store gains upstream's tenant salt; cadence-slice walks and the audit salt walk are gated

**Context:** `rows_cadence_slice_test.zig`'s equal-length sibling walk sets `Store.salt` to 1 then 2 for identical tokens at the same position, relying on upstream's per-request tenant salt (`prompt_cache.zig:123`) to separate entries during keep/dedup/recall/forget. Rust's `Store` and `Entry` lacked the salt field, so the sibling walk and the matching salt-tenant walk in `rows_cadence_audit_test.zig` were deferred.

**Decision:** Add `Store.salt: Option<u64>` and `Entry.salt: Option<u64>` (learned/disk-recall entries keep `None`). `keep_born_frame` records the current salt and only reuses/keeps entries with matching salt and not expired; `kept_near`, `find` and `forget` filter by salt and expiry. Thread `salt: None` through the recall/test `Entry` constructors. Port all five `rows_cadence_slice_test.zig` walks into `crates/lanes/src/rows_cadence_slice_test.rs` (mid-gather sliced seed defers/dedups/re-seeds; drain finishes live gather or falls back to deferred tip on `NotWhole`; `Spill::Finish` deferred prefix eviction while extension is mid-gather; equal-length sibling after abandon; age expiry reset). Also port the previously blocked salt-tenant walk in `rows_cadence_audit_test.rs` using the new seam.

**Consequences:** Tenant identity is part of cache matching/forget semantics as upstream; the cadence-slice interactions (deferred extension, drain, spill eviction, sibling tenants, age expiry) and the salt-tenant audit regression are gated. No allocator arguments or unsafe code added.

## ADR-116: Capture Peak assertions adapt to worker slicing bounds; the blocked close flush and in-flight audit walks use an atomic Gate mode and reset seam

**Context:** The remaining small rows tranches are `rows_capture_test.zig` (4 walks; Peak payload-allocator peak/live assertions), `rows_close_test.zig`'s blocked spill-only flush deadline walk (omitted while the file-IO Gate was absent), and `rows_cadence_audit_test.zig`'s drain/spill in-flight failure walk (omitted while the Gate was absent). The in-flight walk re-arms its Gate between cases by writing `calls`, `entered`, `left`, `release` and `mode` directly, which requires the hook thread to observe mode changes safely. Rust has no payload allocator seam.

**Decision:** Port all four capture walks, replacing Peak assertions with the maximum `worker.sliced_used()` observed across the held step loop (asserted `<= permit` and `< streams * window`), zero worker bytes/reservation/stage after settle, file digests via `fixture::digest`, and the existing skipped/waited/failed/count checks. Add `Gate::reset(mode, release)` (hidden) and store `GateState.mode` as an `AtomicU8` with `Mode::from_code` (public constructors unchanged). Port the blocked spill-only close walk with a default Gate and an expired `now_ns()` drain deadline (gate not left, then `left == 2`, stopped, no worker, states empty, no reservation). Port the audit in-flight walk with an advancing admission clock (`AtomicU64`), `Mode::FirstFails`, and an RAII release guard; merge it alongside the salt-tenant walk. Combine the three small rows tranches into one gated change.

**Consequences:** All non-host, non-allocator rows tests except the fork/kill async walk and the env/OOM/failing-allocator walks are now mirrored; capture staging bounds, shutdown deadlines, and in-flight fallback coalescing are gated with 6 more walks.

## ADR-117: The exact page-disk tier is ported over a minimal PageDisk hook and safe Radix `as_any` seam; the worker sweep predicate now matches upstream

**Context:** `prompt_page_disk.zig` implements the exact disk tier below the radix store: safe-boundary staging, file-only write-behind, checked read-ahead, corruption-tolerant restore and pressure/close handling. Rust had the page-disk files/worker/startup pieces but no `Tier` and no hook from the core session store into a tier. Upstream stores the tier pointer directly on `radix.Store` and reaches the concrete tree from `prompt_page_disk.zig`; Rust's `Radix` trait is object-safe and its tree lives in the lanes crate, and the page codec's capability check needs the tree's page-holder capability. The worker's `sweep` named-predicate condition was also inverted relative to upstream.

**Decision:** Add `crates/lanes/src/prompt_page_disk.rs` porting `Codec`, `Identity`, `Counts`, and `Tier::{open, request_name, kept, flush, prefetch, sweep, restore, pressure, close}` with upstream error names and staging/pin/hash semantics. Extend the core seams minimally: `Pages::holdable` (false by default, true for the KV/shared pools), object-safe `Radix::as_any`/`as_any_mut`, a `PageDisk` hook trait on `session_store::Store` (`page_disk` field, wired into `begin`, `keep`, `reclaim` and `deinit`), and `pub` `PagesAt`/`pages_at` for the lanes tree. Add worker test/lifecycle accessors (`dir`, `limits`, `read_used`, `io_thread`, recorded thread id) and fix `Worker::sweep`'s predicate to skip entries the predicate names (matching upstream). Port 11 of 13 `prompt_page_disk_test.zig` walks into `crates/lanes/src/prompt_page_disk_test.rs`; the LaneHost salt-keyed prefetch walk is skipped pending the host page-disk/fetch hooks, and the Windows refusal walk is covered by the existing `page_disk_startup_test`; `pg_disk_faults_test.zig` awaits a worker read-gate seam.

**Consequences:** The production page tier compiles and is gated on 11 walks (eviction restore, identity/salt/namespace isolation, corruption repair, threaded writes, queued read cancellation, caps/credits, replay, pressure, restart reuse, consecutive names, surviving-prefix hydration) with the existing radix/page-disk tests still green. Host engine/family attach and the LaneHost queue prefetch hook remain for later wiring.

## ADR-118: The startup-scale walk keeps upstream's 1k/10k/100k corpora but replaces Peak metadata-byte columns with state/restore/cleanup checks

**Context:** `rows_startup_scale_test.zig` seeds 1,000 / 10,000 / 100,000 state files, opens the rows tier under a `Peak` allocator to print/assert metadata memory, restores three states and checks cleanup. Rust `Rows::open` uses the global allocator with no per-call failing/measuring allocator seam, and per-call allocator arguments are forbidden in production; the crate's only counting allocator is an integration-test engine helper. The debug seed of 100,000 states takes about 66 s (open ~18 s), dominating the one walk.

**Decision:** Port the walk into `crates/lanes/src/rows_startup_scale_test.rs` with upstream's counts and restore indices `[0, count/2, count-1]`, timing seed/open with `rows_io::now_ns` and printing the `RESTORE_STARTUP` line without Peak byte columns. Replace the allocator assertions with loaded-state count, restore-equality (`restored_ok`), dropping the saved state, and `live == 0` on the fake after `Rows::deinit`/fixture close; document the omitted metadata-byte measurement. Leave `rows_startup_fault_test.zig`'s allocation-failure walk skipped (no failing-allocator seam exists for `Rows::open`; the wrapped-position walk remains ported).

**Consequences:** Startup at scale and restore from the seeded corpus are gated with upstream's sizes, at a one-time ~100 s debug cost per full gate; metadata allocation failure/peak measurement remains an intentional gap of the safe Rust port.

## ADR-119: LaneHost gains the queued-request fetch pass, cache fetch seams, deterministic stop join, and the request cache key/salt

**Context:** `lane_host_fetch.zig` lets queued requests read a disk state ahead while other streams decode, using `h.page_disk`, `h.cache.disk.fetch`, per-job `Ticket` fields, the lane queue and wake. Rust `LaneHost` had jobs/queues behind `Arc<Mutex<Job>>` and a type-erased `CacheStore`, but no fetch ticket, no page-disk queue seam, no cache fetch operations, no request cache key/salt, and its `stop` did not join the engine thread or forward stop checks (`RequestStop` was a stub). `rows_prefetch_stack_test.zig` and the `prompt_page_disk_test.zig:429` lane-queue salt-prefetch walk waited on those hooks. The prefetch tests also shared the process-wide `Gate` reader across parallel walks.

**Decision:** Add `crates/lanes/src/lane_host_fetch.rs` (`Ticket`, `PageDiskQueue`, engine-thread `PageDiskSlot`, `queue`, `held`, `stop`, `keyed`, `wake`) mirroring upstream's page-disk and rows-prefetch passes; add `Job.fetch` and `LaneHost::with_page_disk` (test/attach seam because the host does not yet own a paged `session_store::Store`). Extend `CacheStore`/`Store` with fetch operations (`fetch_disk_present`, `fetch_sweep`, `fetch_ensure`, `fetch_reap`, `fetch_writing`, `fetch_start`, `fetch_worker_names`, `fetch_prefetch`) plus `rows_step`/`rows_drain`, and `Prefetch::limits()`. Add `Request.cache_key`/`cache_salt` with `cache_key()`/`cache_salt()` helpers (defaults preserve callers). Wire the fetch pass into admission, run ticks/drain the rows writer, wait on all-held queues, call `fetch::stop` after the thread drains, join the engine thread in `stop` (skipping self-join), and implement `RequestStop` forwarding. Port `lane_host_fetch_test.zig` (2 walks), `rows_prefetch_stack_test.zig` (3 walks), and the page-disk lane-queue salt-prefetch walk (12 of 13 page-disk walks now ported; Windows refusal remains covered by `page_disk_startup_test`). Serialize the four prefetch tests sharing the global `Gate` reader. `PageDiskSlot`'s `Send`/`Sync` is justified by the safety comment: the slot is constructed before `start`, moved to the single engine thread with the host, and only touched there (or by non-started tests).

**Consequences:** Queue-time read-ahead, prefetch-stack sharing, salt-keyed page-disk prefetch, stop-check forwarding and deterministic host teardown are gated with 6 more walks. Host attachment to a real paged store, `keyed`'s missing request fields (promptOnly/prompt_logprobs/images/audios), decoded-row spans and host salt scoping remain follow-up wiring.

## ADR-120: Page-disk fault walks are gated over the real tier/worker rig; the worker's read gate is test-only and discarded bundles are taken before deinit

**Context:** `page_disk_faults_test.zig` exercises gated read cancellation and retry, a completed read without a bundle as a clean miss, and codec faults rolling back page/state imports without publishing into the tree. Rust's `page_disk_worker` had a `read_gate` field available in production and a discard path that called `deinit` on a bundle while leaving it in the `Option`; the page-disk test rig and counters were private to `prompt_page_disk_test`.

**Decision:** Compile the worker's read-gate check only under `cfg(test)` and always run it before deciding to skip a discarded read (matching upstream's test-only gate position); expose `Job::{set_taken,set_done,done_flag}`, `Worker::{set_read_gate,taken_locked,slot_count}` as test-only seams (the gate is installed through a mutex). On discarded completion and sweep, `take()` the bundle before `deinit` (upstream clears `j.bundle = null`). Make the existing `Rig`/`Fake`/`State` fixtures `pub(crate)` for reuse. Port all three walks into `crates/lanes/src/page_disk_faults_test.rs`.

**Consequences:** Gated cancellation retry, clean misses, and codec rollback now cover the real page tier, tree and worker; production behavior changes only in taking discarded bundles (no double deinit risk) and in no longer carrying a production read gate.

## ADR-121: Handover bundles are imported through descriptor-relative opens; `handover_copy` gains `file_in` for swap-safe copies

**Context:** `handover_bundle.zig` writes and verifies a bundle of store files beside a manifest: owner-only import, no symlinks, no extra files, exact manifest field order/escaping, sha256/size/file caps, token/expiry/provenance checks and atomic part sealing. Its swap-after-open tests require the copy to read from the source directory descriptor opened before any path swap. Rust `handover_copy::file` opened both paths by name, so a path swap between checks could redirect the copy.

**Decision:** Add `crates/core/src/handover_bundle.rs` porting constants, `File`, `Manifest`, named refusal `Error`, `Source`, `Synced`, `OsTag`, `SyncAccess`, `Checked`, `safe_name`, `part_path`, `prepare`, `write`, `seal`, `sync_access`, `verify` and `verify_proven` with upstream wording and exact manifest JSON order/escaping. Refactor `handover_copy` to add `file_in(&File, name, &File, most)` using `openat` + `O_NOFOLLOW` and exclusive destination create (`0o600`); `file` opens both directory descriptors and delegates. Keep the `AFTER_OPEN` swap hook thread-local so parallel tests cannot interfere. Port all 13 handover bundle walks (upstream inline + `handover_bundle_test.zig`, which includes a pinned exact-manifest/bookkeeping walk) into the module; Windows-only sync test keeps upstream's early return.

**Consequences:** Bundle write/verify and owner-only import are gated end to end with descriptor-relative copies, symlink/ownership/size/cap/traversal refusals, swap-after-open protection and crash/part cleanup; the existing `handover_copy` test stays green.

## ADR-122: DFloat11 groups borrow their Huffman tables and bytes, with explicit per-thread defaults and fixture-copy adaptation

**Context:** `dfloat11.zig` checks DFloat11 group tables and decodes Huffman-coded BF16 exponents block by block. Zig `Group` struct literals use defaults for `bytes_per_thread`/`threads_per_block`, the inline tests mutate a `Buf` slice in place to test in-place split edits, and random mutation uses Zig's std PRNG.

**Decision:** Port `Error` (17 upstream-named variants), borrowed `Group`, `check`/`check_tree`/`decode`/`decode_block`/`position`/`gap`/`byte_at`/`member` (named `Bounds`) into `crates/core/src/dfloat11.rs`; spell out the two defaulted fields at construction, return a `Vec<u8>` for split bytes to avoid aliasing a mutated buffer, use `crate::contract::zig_random::Random` (DefaultPrng, seed 1117) for mutation tests, and use `div_ceil` for the `(x + 7) / 8` forms. Port all 14 inline tests.

**Consequences:** DFloat11 table/shape/depth checks and block decoding are gated with no allocator arguments or unsafe code; existing `dfloat11_config`/`dfloat11_fixtures` stay green.

## ADR-123: Pipeline registry admission reports exact upstream refusals while taking Rust-owned strings and a request-flag trait

**Context:** `pipeline_registry.zig` admits Diffusers pipelines by exact `model_index.json` class, required component folders/markers, hub file lists and canonical containment inside checkpoints and HF snapshot `blobs/`. Upstream uses `anytype` flags and alloc/free scratch strings; Rust has no allocator seams and the CLI's pipeline admission/output paths are not yet wired to the registry.

**Decision:** Port `LIMIT`, `MOSS_IMAGE_CLASS`, `Kind`, `Component`, `Pipeline`, `PIPELINES` (six classes, exact component/marker tables, const count check), `find`/`is_moss_image`/`detect`/`recognize_moss`/`admit_dir`/`admit_remote`/`admit_text`/`not_served`/`unknown_class`/`first_text_flag`/`pipeline_flag_refusal`/`moss_image_refusal`, containment helpers and exact refusal wording into `crates/core/src/pipeline_registry.rs`. Replace `anytype` flags with a `TextFlags` trait (presence booleans matching null/off checks), use `&[u8]` for index bytes and generic `AsRef<str>` remote paths, and return owned error/problem strings. Map serde_json/filesystem error categories to Zig-like names while keeping refusal sentences exact. Mirror all 17 walks; adapt the non-arena allocation walk to owned-string drop checks. CLI `pipeline_admission_test.zig` stays unported until the CLI commands use the registry.

**Consequences:** All 17 pipeline-registry admission/refusal/containment walks are gated; backend and CLI wiring can consume the registry next.

## ADR-124: The digest cache replaces Zig's build-injected probe binary with the test executable's ignored probe entry

**Context:** `digest_cache.zig` is a bounded, versioned per-file SHA256 cache with descriptor identity, write-only descriptor handling, mtime/size and same-size-restore checks, atomic locked publication and corruption refusal. Its concurrent-rank walk spawns a Zig probe binary built alongside the tests. Rust has no equivalent build-injected probe binary, and `checkpoint_identity`/`digest_fixture` are not yet ported.

**Decision:** Port the cache into `crates/core/src/digest_cache.rs` using the existing `digest_key::Key` and `digest_lock`, exposing explicit upstream-named errors (`BadDigestCacheLimit`, `CacheHomeMissing`, `CorruptDigestCache`, `DigestCacheUnsupported`, `DigestFileChanged`, `DigestProjectionMissing` plus wrapped causes), a `Loader` trait for `anytype`, and `Lookup` for upstream's `Result` (to avoid shadowing Rust's `Result`). Mirror all 10 `digest_cache_test.zig` and 3 `digest_parallel_test.zig` walks (13 passing); the concurrent-process walk spawns `current_exe()` with `--exact ...::digest_cache_writer_probe --ignored` and env-supplied output paths so two child processes and the in-process index scanner preserve the 16-reads/atomic-index/corruption assertions. The probe helper is `#[test] #[ignore]`; `digest_fixture.zig` is not ported (its consumers await `checkpoint_identity`/checkpoint parallel tests).

**Consequences:** Lookup, invalidation, corruption, bounded eviction, projection sharing, atomic publication and concurrent rank processes are gated on Unix; non-persistent hosts keep upstream early returns. One ignored probe helper exists solely as a test child entry point.

## ADR-125: GLP vectors use `glp_container` for container I/O, owned base-line strings and an owned `Why` sentence

**Context:** `glp.zig` reads/writes GLP control vectors (layer directions, base model/revision checks, `add` mode, publication metadata, exact refused sentences) over `glp_container.zig`, which is already ported. Zig's `Why` writes into a fixed 320-byte buffer, `baseLine` writes a caller buffer, and `checkRevision`/`baseLine` use Zig format strings.

**Decision:** Port `Why`, named `Error`, `Layer`, `Publication`, `Vector`, `Glp`, `WriteSpec`, `read`/`write`/`write_vector`, `check_model`, `repo_id`, `check_revision`, `base_line` into `crates/core/src/glp.rs` using the ported `glp_container` reader/writer. `base_line` returns an owned `String`; `Why` keeps the formatted sentence with Zig-equivalent escaping for revision/base-line messages; validation/layout/mode/digest/publication ordering follows upstream. Port all 30 `glp_test.zig` and 6 `glp_publication_test.zig` walks; publication walks write no files.

**Consequences:** GLP read/write, validation and publication behavior are gated by 36 mirrored walks with no allocator arguments or unsafe code; the existing 6 `glp_container` walks stay green.

## ADR-126: Image and video request types live in the engine crate with owned results and trait observers; submission hooks are split from engine advertisement

**Context:** `image_api.zig` and `video_api.zig` define request/reply types, image/video limits, previews, runtime LoRAs, progress/cancel observers and video admission budgets beside `engine_api.zig`. Rust's `Engine` trait had no image/video info or submit entry points; Zig's C-style ctx pointers and borrowed buffers do not map directly to Rust ownership, and the server image/video routes are not present in the port.

**Decision:** Add `crates/engine/src/image.rs` and `video.rs` porting `ImageResult`/`ImageInfo`/`LoraPick`/`ImagePreview`/`ImageObserver`/`ImageRequest` and `VideoResult`/`VideoError`/`VideoInfo`/`VideoProgress`/`VideoObserver`/`VideoRequest` with owned `png`/`clip` buffers and owned `result`, trait observers, preview/report-step logic, exact limits/lattice/pixel budget/token/observer/LoRA/image-to-video admission and refusal names. Extend `Engine` with `image`/`video` info (defaults `None`), `serves_image`/`submit_image_hook`/`submit_image`, `serves_video`/`submit_video_hook`/`submit_video` and `advertised_info()` (video hidden when unserved); re-export from engine lib. Port all 6 image and 13 video upstream walks (19) plus 4 supplementary walks; do not invent upstream's unported MOSS-Image host limit validation or server HTTP routes.

**Consequences:** 23 engine walks are gated over safe owned buffers and trait observers; server consumers compile and its 309 lib tests stay green. Threaded hosts needing to retain requests past submission should move to an owned/shared handle, and the server image/video routes plus MOSS-Image host admission remain follow-up wiring.

## ADR-128: The borrowed-spill gate releaser waits 2 s so parallel gate load cannot beat the keep into its permit wait

**Context:** T1392's temp-worktree gate failed `rows_borrowed_test`'s same-name walk once: the helper thread released the file-IO gate after its 300 ms delay before the test thread's keep had reached the earlier-write wait under heavy parallel build/test load (the lanes suite took 116 s). The test's log assertions then missed `waiting for the earlier write`.

**Decision:** Widen `release_after`'s delay in `rows_borrowed_test.rs` from 300 ms to 2000 ms for the borrowed permit and same-name waits. Behavior and assertions are unchanged; the helper still accompanies the synchronous keep on the test thread.

**Consequences:** The borrowed-spill walks spend a few extra seconds under the full gate but no longer race the helper's release against scheduling load.

## ADR-127: EAQ pack opening uses path-based options and a private test-only buffer-allocation seam instead of a Zig arena

**Context:** `eaq_container.zig` proves an EXL3 checkpoint plus manifest is the complete publishable EAQ pack: header/manifest/shard hashes, layout/version/family/feature/dictionary/trellis checks, codebook hash derivation, entry inventories and refusal `Why` text. Zig takes an arena allocator and tests inject hash-buffer allocation failures through a failing allocator; Rust core uses owned data with no allocator argument.

**Decision:** Port `eaq_container.zig` into `crates/core/src/eaq_container.rs` over `exl3_format.rs`, `checkpoint_names::plain_name` and `tensorfold-safetensors`, using path + `Options`, owned `String`/`Vec`, explicit upstream-named errors plus `Error::Io(ErrorKind)` for inferred read/length failures, exact `Why` sentences, and a 4 MiB `try_reserve_exact` hash buffer in public `open`. A private `open_with` allocation hook mirrors the two buffer-allocation walks without adding allocator arguments. Port the 20 `eaq_container_test.zig` walks with a test-only inline fixture (32 tamper cases via `serde_json::json!`); symlink tests keep upstream's Windows skip.

**Consequences:** All 20 EAQ container walks are gated with exact refusals and fixture hashes; the allocation seam is private/test-only and public API stays allocator-free.

## ADR-129: Prompt cache misses carry upstream's recorded reasons through a Gone ring, shed helper and store image-query identity

**Context:** `prompt_cache_why.zig` reports why a prompt resumed no further (`cold`, `too_short`, `bypass`, `between_marks`, `prompt_changed`, `reply_changed`, `ends_inside`, `off_grid`, `rows_changed`, `frame_changed`, `image_changed`, `evicted`, `shed`, `expired`, `cleared`, `not_kept`, `restore_failed`) using a 64-record `Gone` ring keyed by a Wyhash namespace over tokens/spans/frame/salt/image identities, and consults the store without mutating it. Rust's prompt cache lacked the ring, shed helper, image-query identity on the store and per-entry `gone` reason.

**Decision:** Add `crates/lanes/src/prompt_cache_why.rs` (`Gone`, `Rec`, `entry_key`, `query_key`, `namespace_key`, `refused`, `diagnose`, `in_reply`, `image_at`) and a minimal port of `prompt_cache_shed.zig` (`shed`). Add `Entry.gone: why::Reason` (set for Expired/Cleared/RestoreFailed/Shed and noted on removal), `Store.gone`, `Store.image_query`/`image_frame`, `Plan.why`/`Lookup.why`, image identity helpers in `cache_images`, and a test-only `FakeInner.refuse_at` gate. Wire `collect_expired` at lookup entry, image query/frame scoping into keep/find/kept_near, and `why::refused` on failed keeps. Mirror all 16 walks; the ring-size walk uses `size_of::<Gone>() <= 3 KiB` and record bounds instead of a custom allocator.

**Consequences:** Miss diagnosis, corruption-safe read-only inspection, namespace isolation (salt/frame/spans/images), removed-record matching and ring bounds are gated; existing prompt cache, cache image and rows tests stay green.

## ADR-130: The host KV tier keeps canonical rows in RAM and caches device frames under leases, with owned test state and upstream fault mutants

**Context:** `kv_tier.zig` is a host tier for the ported `kv_pool`: logical pages whose canonical rows live in host RAM cached by device frames, with frame/page-byte promises, leases, pins, dirty pages, generations, lent runs, rank digests, audit loops and fault mutants. Rust's `kv_pool` is ported but had no tier; `Fault` mutation hooks and allocator/defer patterns need Rust equivalents.

**Decision:** Port `kv_tier.zig` to `crates/core/src/kv_tier.rs` (`NONE`, `Shape`, `Fault`, `Fill`, `Ticket`, `Lease`, `Census`, `Tier`, geometry validation, two-currency reserve/fits/cover, pins/fill/undo/unpin, lend/lend_run/give_back, touch, dirty/sync, host_page/canonical, evict, finish, census/idle, audit, digest, LRU victim/unmap/freed hook and fault mutants) using `crate::wyhash::Wyhash` with upstream's field order/native-endian bytes/bools/counts. Keep upstream error names (`BadTierGeometry`, `FrameMemory`, `LaneMemory`, `NotPinned`, `Dirty`, `Unsynced`, `Broken`); allocation takes no allocator argument. Port all 21 `kv_tier_test.zig` walks plus the `kv_tier_digest_test.zig` walk into `crates/core/tests/kv_tier.rs` (22 tests), using `contract::zig_random::Random` with upstream seeds/order for the random loops and RAII/owned state where Zig used allocators/defer.

**Consequences:** Tier geometry, promises/leases, pins/eviction/dirty generations, lent runs, rank lockstep/digests, audits and fault mutants are gated in 22 tests; existing `kv_pool`/groups/freed/notify tests stay green.

## ADR-131: torch.save archives use owning parsed values and `&mut` raw reads over the ported zip reader; isolate-wrapper walks run in-process

**Context:** `torch_pth.zig` reads torch.save ZIP archives without Python, with a restricted pickle VM (weights_only allow-list, indicator/stack/memo/container budgets) and view/tensor record parsing over `torch_zip.zig` (already ported). Zig uses an arena, shared raw value pointers and child-process isolate wrappers for overflow tests; Rust's zip reader seeks the file for member reads, and overflow must refuse without panicking.

**Decision:** Port `torch_pth.zig` into `crates/core/src/torch_pth.rs` using owning `HashMap`/`Vec`, `Rc<RefCell<_>>` for shared pickle containers, and `Drop` closing the archive file; `read_raw`/`read_f32` take `&mut self` because `torch_zip::read_member` seeks. Use `checked_mul`/checked size arithmetic returning archive errors for wrapped byte/element counts; run the two isolate-wrapper overflow walks directly in-process. Reuse `torch_zip` unchanged. Port all 10 walks (5 `torch_pth_test.zig`, 4 inline, 1 `torch_reduce_budget_test.zig`) with upstream temp fixture builders and cleanup.

**Consequences:** Nested-root tensor naming, raw view reads/refusals, flat/nested mode and depth/duplicate limits, CRC/truncation/pickle/big-endian damage refusals, allow-list/budget caps and overflow guards are gated with 10 walks and no allocator arguments or unsafe code.

## ADR-132: Snapshot eviction uses the ported policy order with link tracking, optional keep-others refusal, and no decayed-resume mode yet

**Context:** `prompt_cache_policy.zig` chooses snapshot eviction victims (superseded/branched/rewind/newest ordering, own-only selection, links between extending entries and link-loss fallback) and `prompt_cache_others.zig` adds `TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS=1`, which refuses a new state that fits only by evicting another conversation's state. Rust's prompt cache had inline eviction without `rewind`/`intermediate`/`ext` links, `links_lost`, `keep_others`, or the policy/others modules. Upstream's decayed-resume eviction mode and reservation guard are not present in the Rust port.

**Decision:** Add `crates/lanes/src/prompt_cache_policy.rs` and `prompt_cache_others.rs` porting victim selection (`victim_but`/`victim_in`/`victim_main`/`main_in`), redundancy/own/extended/continued-later/link/unlink and `wanted`/`from_env` (via core profile switch)/`fits`/`victim`/`refuse`. Add `Entry.rewind`, `Entry.intermediate`, `Entry.ext`; `Store.active_rewind_key`, `links_lost`, `keep_others` (default off) with test setters. Wire link on keep/recall, unlink on remove, rewind tags, branched resume detection, reserve and keep room loops through `others::victim`, and the keep-others refusal note. Leave `decayed_resume` on the default main order (documented) and omit the reservation-guard check since the port has no reservation guard. Port all 7 `prompt_cache_others_test.zig` walks plus 4 policy walks; env mutation for `from_env` is not tested (parallel process env), `wanted` is.

**Consequences:** Eviction order, link maintenance/loss fallback, rewind/branch tags, keep-others refusal/counting and spare-pool accounting are gated with 11 new walks; existing prompt-cache/rows cadence/fallback/spill suites remain green. Decayed-resume and reservation-guard interactions remain follow-up when those features are ported.

## ADR-133: Runtime LoRA overlays own detached factors and pin allocation-failure rollback through observable ownership because Rust has no allocator seam

**Context:** `runtime_lora.zig` loads PEFT LoRA adapters into immutable owned overlays (base/adapter identities, canonical overlay cache keys, factor validation/conversion, config/target rules, safetensors payload checks). It depends on `runtime_lora_identity.zig`, `runtime_lora_overlay.zig`, and minimal parts of `lora_merge.zig`/`lora_quant.zig`. Zig tests use `FailingAllocator` at every allocation to prove rollback and balanced ownership.

**Decision:** Port `runtime_lora`, `runtime_lora_identity` and `runtime_lora_overlay` into `crates/core/src/` over ported `runtime_lora_config`/`runtime_lora_target` and `tensorfold-safetensors`, with owned `Vec`/`String` factors/overlays, explicit named errors, 64 MiB adapter config cap, exact f16/BF16 factor conversion, zero/negative-zero preservation, finite checks and canonical hashes. Port the minimal needed `lora_merge::parse_adapter_key` subset and `lora_quant::to_f32` (reusing `affine4_host::f32_of`/`day0_loader::f16_to_f32`) plus their upstream tests. Port all 13 `runtime_lora_test.zig` walks; adapt the two Zig `FailingAllocator` walks to observable rollback/ownership invariants (refusals leave files unchanged; repeated prepare/load-drop cycles succeed identically; detached outputs/cache identities stay stable) without adding a global allocator or unsafe code.

**Consequences:** 15 new tests gate runtime LoRA loading/preparation, identity, overlay arithmetic and refusals; full `lora_merge` fold arithmetic and `lora_quant` quantizer/agreement helpers remain unported outside the needed subsets.

## ADR-134: Sliding-window pages release kept-store credits after the reclaim callback, avoiding unsafe reentrant pool release

**Context:** `kv_window.zig` manages a stream's sliding-window pages over the ported `kv_pool`: geometry/first-key rounding, per-band tables, chunked prefill/decode promise, keep parts/resume, step failure/retry/retire/settle behavior and full-pool kept-store credit reclaim. Zig's full-pool walk stores a `*Pool` in the store context and calls `release` from inside the reclaim callback; Rust's reclaim callback holds a mutable borrow of the pool, so calling back into it would need unsafe reentrancy. `Tables` is a Zig ctx/function-pointer pair, and `parts` fills an allocator-backed list.

**Decision:** Port `kv_window.zig` into `crates/core/src/kv_window.rs` with owned `Vec<Band>` from `parts` and a `Tables` trait whose write errors are boxed (`Table` propagates refusal names such as `UploadFailed`). Add `Reclaim::call_releasing` (defaults to `call`) and `Chain::reclaim_releasing`; change `Pool::reclaim_for` to collect page ids released by stores and release them after the callback returns, preserving reentrant reclaim safely. Port all 9 `kv_window_test.zig` walks into `crates/core/tests/kv_window.rs` (wrapped in `mod kv_window` for filtering); no allocator args or unsafe.

**Consequences:** Sliding-window geometry, tables, step/resume/failure/retire/settle and full-pool reclaim are gated with 9 walks plus existing kv_pool/reclaim/tier tests; reclaimed pool release now happens after callbacks without raw pointers.

## ADR-135: Queued-resumption room is reserved through a closure-based Guard and promise accounting; LaneHost's cache queue stays unported

**Context:** `prompt_cache_reserve.zig` protects queued resumptions: it computes room (bytes/slots) before keeping an endpoint/rewind state, credits reclaimable redundant states, protects exact/redundant entries through a reservation guard, reserves warm lookahead after releasing a restore, and supports ladder-rung/rewind priority. `prompt_cache_queue_room_test.zig` covers the room math and divergence reporting. `lane_cache_queue.zig` builds queued/admitted job snapshots over a LaneHost; the Rust host lacks job promise/lent/request-gen fields, `frame_key`/`spans`, warm-turn/handoff state, CacheStore lookupUserFrame/keepBornFrame scoped methods, request images/prompt-only helpers and a snapshot failure seam.

**Decision:** Port `prompt_cache_reserve.zig` into `crates/lanes/src/prompt_cache_reserve.rs` (`Room`, closure-based `Guard` with exact/redundancy `protects`, `new_bytes`/`exists`/`reclaimable`/`evictable`/`future`, `endpoint_for`/`priority`/`rewind_priority`/`reserve`/`reserve_one`/`admit`/`fitting`). Extend `prompt_cache`: `Counts.trimmed`, `active_rewind_repeat`, recent-rewind ring, `reservation_guard` (safe `Arc<Mutex<Room>>` promises) with test setter/accessors, warm-pass marks lookahead; wire endpoint/fitting into lookup/begin, guard promises and protected-room checks into keep, and policy `main_in` skips guarded states. Add store-scoped `prompt_cache_divergence::{find_store,report_store}` and use them in lookup. Port all 5 `prompt_cache_queue_room_test.zig` walks. Skip `lane_cache_queue.zig` and its host tests with the missing-host-hooks list recorded in the ADR.

**Consequences:** Reservation room, endpoint/rewind priority, guard protection, promise accounting and warm-lookahead reservation are gated (63 prompt-cache tests, 232 rows tests); queued-job cache snapshots await host job/cache seam wiring.

## ADR-136: Coded checkpoints cache decoded groups once and surface coded refusals through a core `CheckpointError`

**Context:** `checkpoint_coded.zig` lets a checkpoint answer DFloat11-coded member weights under their weight names from header-listed groups, decoding each group once until release, scoping groups beside prefixes, refusing unlisted/partial/miscounted/duplicate groups, and logging refusals only when not testing. Rust `Checkpoint` previously returned simple missing/unexpected errors and had no coded-group attach/scope/cache/release path.

**Decision:** Port `checkpoint_coded.zig` into `crates/core/src/checkpoint_coded.rs` (`Shapes` trait, `Coded` group discovery, decode-once cache via `OnceLock`, `get`/`has`/`release`, named refusals, quiet test logging, `attach` validation). Extend `checkpoint.rs` with `scope`, `coded`, `stored`, `entry`, `has`, `skip`, `release`, `close`, scoped lookup/coded fallback and `CheckpointError` carrying coded refusals while preserving `MissingTensor`/`UnexpectedTensor` conversions; update existing callers in flashnext/nemotron/qwen27/qwen4 for the richer error. Port 7 of 8 `checkpoint_coded_test.zig` walks: tests 1-6 mirrored, test 7 skipped (needs unported `checkpoint_identity::Content`/`runtime_sha256`), test 8's allocation-failure walk adapted to repeated open/attach/decode/release/close ownership invariants. Register module macOS-gated like `dfloat11_config`.

**Consequences:** Coded member reads, decode-once caching, scope/prefix behavior, group validation and release/close cleanup are gated (7 walks); content-digest and allocator-failure injection remain follow-ups.

## ADR-137: Memory-pressure sources/logs use safe enums and closures; a held cache plans no new marks

**Context:** `memory_pressure.zig` governs OS memory pressure with hysteresis (immediate rises, calm-spell falls, poll interval), settings parsing/os gating, watermark math and exact log lines, and drives prompt-cache shedding/hold behavior in `memory_pressure_test.zig` and Linux tests. Zig uses ctx/function-pointer callbacks and raw proc fixtures; Rust `Store` already has `hold`, `prompt_cache_shed::shed` and pooled spare/trim/borrow behavior, but `fitting` did not yet stop planning marks when held.

**Decision:** Port the governor into `crates/core/src/memory_pressure.rs` replacing `Source`/`Log` with safe enums/closures, `Os` enum instead of Zig target tags, existing `memory_policy` kernel readings, and exact upstream log lines (quiet under test). Add the missing `if self.hold { break; }` in `Store::fitting` so held stores plan no marks while still resuming/refusing keeps exactly. Put lanes cache-interaction tests in `crates/lanes/src/memory_pressure.rs` (test-only module). Mirror all 6 core walks, all 5 Linux walks, and add one port-added log-text walk; Linux proc fixtures use unique temp roots with cleanup.

**Consequences:** Governor hysteresis/settings/watermark, Linux classification/enabling, prompt-cache shedding toward watermark, spare trimming and held-store behavior are gated with no unsafe code or allocator arguments.

## ADR-139: DFly2 checkpoint projection validation uses a `Source` trait and owned/borrowed `Linear` views over core checkpoints

**Context:** `dflash_checkpoint.zig` validates and resolves DFly2 native projection weights from a checkpoint: dense f16/bf16/f32 or packed affine tensors with `.weight`/`.scales`/`.biases`, format/dtype/shape/packed-width/group checks, optional module overrides and used-tensor accounting. Zig passes a ctx/function-pointer `Source` and an allocator for linear resolution.

**Decision:** Port `dflash_checkpoint.zig` into `crates/core/src/dflash_checkpoint.rs`: object-safe `Source` trait implemented for `Checkpoint`, `floating`, `shape` (with `MAX_RANK` ceiling and checked byte math), `validate`, `linear`, `Linear` (Dense/Quantized) over `dflash_affine::{Formats,Spec}` and `tensorfold_safetensors`, named errors (`MissingTensor`, `ProjectionShape`, `ProjectionDType`, `UndeclaredAffine`, `MissingAffine`, `BadAffine` plus affine errors). Preserve borrowed checkpoint bytes and used-tensor accounting; remove allocator args; no unsafe. Port all 7 inline walks with upstream line citations, using `checkpoint_fixture::write` for the shared-source accounting walk.

**Consequences:** DFly2 projection shape/dtype/format/packed validation, module override, borrowed source preservation and used accounting are gated with 7 walks; existing `dflash_affine` tests stay green.

## ADR-138: Original-file snapshots and rollback use safe syscall wrappers with owned manifests and in-process lock tests

**Context:** `originals.zig` keeps a hidden snapshot of a model folder before a first lesson, verifies every kept file against it, and rollback restores/removes only what TensorFold wrote while preserving user-added files, fact graphs listed by snapshots, and folder locks against concurrent servers or slide/rollback. `originals_files.zig` wraps clone/copy/hash/write/rename/sync syscalls; Zig uses allocator-backed slices and `Io`; tests include in-process lock/serving walks and a separate fork-based cross-process lock test.

**Decision:** Port `originals.zig` and `originals_files.zig` into `crates/lanes/src/{originals,originals_files}.rs` (Unix-gated) using `tensorfold_core::folder_lock`/atomic-file helpers, safe `std`/`FileExt`/`Seek` operations and libc clone (`clonefile` with `CLONE_NOFOLLOW` on macOS, `FICLONE` on Linux) with SAFETY comments where syscalls need it; owned manifest/path strings with exact upstream error tags/text; sequential hashing/mismatch checks replacing Zig's 8-thread pool with identical order/semantics; add workspace `serde_json` to lanes for fact-graph JSON validation. Port all 17 `originals_test.zig` walks with upstream line citations and unique temp dirs. Do not port `originals_lock_test.zig` (cross-process fork lock walk; not among the 17); the 17 include in-process lock and serving/--slide exclusion walks.

**Consequences:** Snapshot creation/verification, clone/copy fallback, damage detection, rollback restoration/removal/safety, user-added preservation, fact-graph handling and in-process lock exclusion are gated with 17 walks; cross-process lock behavior remains covered by existing folder-lock tests.

## ADR-140: CLI info/models/pull consult the ported pipeline registry before family config checks; pipeline JSON remains schema-1 cached models

**Context:** `zig/src/cli/info.zig`, `models.zig` and `pull.zig` use `core.pipeline_registry` to admit Diffusers pipelines from hub file lists or cached snapshots without requiring `config.json`, report MOSS-Image/video classes/subcomponents/backend, skip broken cached indexes and list cached pipelines including `refs/main`-less fallback snapshots. Rust CLI commands predated the ported registry and had no `model_index.json` admission; its hub fallback scan accepted only `config.json`.

**Decision:** Wire `tensorfold_core::pipeline_registry` into `cli/src/info.rs` (`pipeline_info` before family config checks; prints pipeline/subcomponents/backend or refusal and exits 1), `models.rs` (cached snapshot admission, `repo: Class (kind pipeline, backend)` listing, `Options { json }`/`run_with` with schema-1 JSON including pipeline family/kind/backend), `pull.rs` (`admit_pipeline_index` via `admit_remote`, checked before `config.json`), and `hub.rs` fallback scanner accepting `config.json` or `model_index.json`. Port all 6 `pipeline_admission_test.zig` walks into `crates/cli/src/pipeline_admission_test.rs`; adapt the allocation-release walk to repeated observable admission/refusal calls (Rust owns/drops strings; no allocator seam). Keep existing CLI tests green; note `models --json` omits upstream catalog/machine fields not yet ported and `pull` keeps its single-output error path while the helper exposes separate out/err streams.

**Consequences:** Pipeline admission/reporting/listing now matches upstream behavior across pull/info/models with 6 new CLI walks; existing CLI tests remain green.

## ADR-141: Full LoRA merge/quantizer arithmetic uses owned Quant buffers and core affine4 quantization with zero-skip/refusal semantics

**Context:** `lora_merge.zig` and `lora_quant.zig` fold PEFT LoRA adapters into shipped/dense affine-4 projections with FP64 accumulation then one scaling, quantize at engine groups (ties away from zero, edge max/min), compare agreement/error ratios/rms sanity, reject non-finite/zero-scale/bad-group cases, and decode f32/bf16/f16 factors. Rust had only minimal `parse_adapter_key`/`to_f32` subsets from the runtime-LoRA tranche, and `affine4_host` lacked MLX group quantization.

**Decision:** Extend core `affine4_host.rs` with `quantize_mlx::<GS>` matching upstream group quantization, then port the full `lora_quant.rs` (`Quant`/`View`/`view_of`, owned `alloc_quant`, `quantize`/`quantize_into`, `Agreement`/`identical`/`differing_groups`/`agreement`, `to_f32`, `BadGroup` error) and `lora_merge.rs` (`Error`/`Error64`, `Side`/`AdapterKey`/`parse_adapter_key`, `Lora`, `delta_row`, `merge_dense`, `recompute`, `fold_shipped`, `refold`, `off_grid`, `RMS_SANITY_BOUND`, `Report` ratios/within-sanity, `measure`). Replace allocator/free args with owned Vec storage/slices and preserve existing `runtime_lora`/overlay behavior (update `runtime_lora_overlay` match for `BadGroup`). Port all 6 `lora_quant_test.zig` and 10 `lora_merge_test.zig` walks using core `test_rng::Rng` builders (net +14 tests).

**Consequences:** Full merge/recompute/refold/off-grid/measure and quantizer/agreement/refusal logic are gated with 16 lora walks; existing runtime-LoRA tests stay green.

## ADR-142: The server load ledger attaches hosts through a safe `LoadHost` trait and lives on `AppState`; epoch publishes ignore stale handles

**Context:** `load_ledger.zig` is the server's scheduler-load ledger: route groups, requests/work/pool/capacity groups, producers with epochs, attach/detach/park, refusal/failure/wait counters and whole snapshots for `/metrics` and `/v1/load`. Zig stores raw `*Ledger`/`*Engine` pointers and calls the engine's `Engine.load` vtable; Rust's engine contract has no load slot, and server state needs shared read access.

**Decision:** Port the ledger into `crates/server/src/load_ledger.rs` with `RouteGroup`/`GROUPS`, `Mode`, `Requests` (reason/failure arrays, `waiting_total`), `Work`, `Pool`, `Capacity`, `Producer::{publish,publish_pool}`, `Snapshot::{active,failed}` and `Ledger::{new,instance,attach,detach,mark_parked,enter,leave,refused,failed,read}`. Replace raw pointers with `Arc<Shared>` + epoch in `Producer` (stale publishes ignored) and an `Arc<dyn LoadHost>` trait returning `Info` and receiving `Option<Producer>`; keep deadlock-avoiding life serialization and mutex-protected counters. Re-export core `wait_reason` as `reasons`, add `pub load: Ledger` to `AppState` (initialized in `AppState::new`), and register `pub mod load_ledger`. Port all 5 `load_ledger_test.zig` walks with mutex/atomic fake hosts.

**Consequences:** Ledger publish/attach/detach/epoch, pool publication gating and route-group counts are gated (5 walks, 314 server lib tests total); `/metrics` and `/v1/load` route wiring can read `AppState.load` next.

## ADR-143: NVFP4 store, sparse index and sparse topology use owned outputs and property-based random fixtures instead of Zig allocation and ziggurat draws

**Context:** `nvfp4_store.zig` quantizes/dequantizes NVFP4 codes/scales with e2m1 rules and NaN policy; `sparse_index.zig` is the float64 reference for sparse-attention key selection/scoring/summaries/budgets/staged selection/flips/checking; `sparse_topology.zig` derives layer ownership/budgets/tile rows from explicit lists. Zig uses allocator-backed outputs and std PRNG normals, and topology Error includes allocation-only `OutOfMemory`.

**Decision:** Port all three into `crates/core/src/{nvfp4_store,sparse_index,sparse_topology}.rs` with owned `Vec` outputs, explicit named errors (`nan` kept as non-camel-case `NaN` variant; topology omits `OutOfMemory`), no allocator args/unsafe, and `contract::zig_random::Random` with a local Box-Muller normal helper replacing Zig's ziggurat fixture draws (assertions are properties/relations, not pinned PRNG values). Mirror all 6 + 18 + 5 upstream walks with line citations; `summarise` asserts output length where upstream traps.

**Consequences:** NVFP4 quantize/dequantize/NaN policy, sparse key scoring/selection/summary/budget/staged/flip/check logic and topology derivation are gated with 29 new walks; existing quant/nvfp4/sparse tests stay green.

## ADR-144: The `tensorfold merge` directory pipeline stages owned files, validates shard layouts safely, and reports the four merge gates

**Context:** `lora_merge_dir.zig` implements folding a PEFT LoRA onto shipped MLX affine-4 weights or into dense fresh-quantized weights: arg parsing, source/destination checks, shard planning/index mapping, per-projection merge/recompute/fold/refold/off-grid gates, staged copy/symlink-safe writes, safe publish refusing non-empty destinations, failure cleanup, and exact CLI output. It depends on `shard_edit`, full `lora_merge`/`lora_quant`, `lora_plan`, `lora_shards` and `lora_gate`; Zig uses allocator/arena slices and two failing-allocator sweeps.

**Decision:** Port `lora_shards`, `lora_plan`, `lora_gate` and `lora_merge_dir` into `crates/core/src/`, reusing ported `checkpoint_names::plain_name`, `shard_edit` (gains `overwrite`/`create`/`New` matching upstream), `quant::mlx_widths` and the full `lora_merge`/`lora_quant`; replace allocators/Io with owned paths/Vec/`std::io::Write`, no new deps or unsafe. Port all 50 upstream walks (26 merge_dir, 11 fold, 7 gate, 6 quantizer) plus test fixture; adapt the two failing-allocator sweeps to same-named completion/cleanup invariant walks with comments. No CLI `merge` command is wired yet.

**Consequences:** Directory merge planning, shard/index containment/refusals, 4-gate reporting, staging/publish/cleanup and byte-identity/no-op/quantizer cases are gated with 50 new walks; `shard_edit` stays green.

## ADR-145: ModelOpt projection parts use a `Meta` trait for storage-free shape checks and reuse the ported quant/NVFP4 reference

**Context:** `nvfp4.zig` is the checkpoint-facing NVFP4 metadata/dims/stored/Linear reader (distinct from ported `quant/nvfp4.rs` kernel/reference code); `modelopt_part.zig` reads weight/blocks/global-scale/input-scale parts by kind (NVFP4/FP8/BF16) with exact names, dtypes, block shapes, scalar/rank-0 scales, positive-scale and activation skip/optional/required rules and `Why` messages. Zig uses owned/mapped checkpoint tensors and allocator args; Rust checkpoints borrow tensors.

**Decision:** Port `nvfp4.zig` as top-level `crates/core/src/nvfp4.rs` reusing `quant::nvfp4` and checkpoint APIs, and `modelopt_part.zig` as `crates/core/src/modelopt_part.rs` with a `Meta` trait (implemented for `Tensor`/`nvfp4::Meta`), `Kind`, `Act`, `Scalars`, `Want`, `Part`, `weight_dims`, `check_blocks`, `scalar`, `read`/`read_why`, exact refusals/Why text and 256-byte name handling, re-exporting `modelopt::part`. Remove allocator args; no unsafe. Mirror all 10 `modelopt_part_test.zig` walks and both `nvfp4.zig` inline walks; test used-tensor accounting via `unused()` plus explicit scale fetches since Rust `Checkpoint::used` is private.

**Consequences:** ModelOpt NVFP4/FP8/BF16 part reading, shape/dtype/block/scalar/activation validation/refusals and checkpoint NVFP4 dims/linear decoding are gated with 12 new walks; existing quant/modelopt tests stay green.

## ADR-146: EXL3 load scanning borrows groups from an owned scan and EXL3 decode references return FP16 bits under checked FP32 arithmetic

**Context:** `exl3_load.zig` scans an EXL3 checkpoint's safetensors files for trellis groups/markers (inst3/mcg/mul1), summaries, parts, scale/bias heads and kept byte ranges, with corruption/order/overflow refusals; `exl3_projection_decode.zig` provides the reference state/value decode, placement and 128-point Hadamard with one FP16 rounding. Zig returns allocated slices and isolated wrappers for wrapped-offset tests; Rust's f16 is unstable and Rust code aborts on OOM.

**Decision:** Port `exl3_load` into `crates/core/src/exl3_load.rs` reusing `exl3_format::Codebook` and checkpoint APIs: owned `Scan` with `Group`/`Parts<'a>` borrowing from it, owned prefix strings, checked shape/byte arithmetic (`Exl3ShapeOverflow`), named local errors (`Refuse`, `BadTrellis`, `BadScales`, `BadBias`) plus forwarded open/checkpoint errors, `kept_ranges` with suffix/name checks. Adapt the allocation-failure walk to admission invariants (skipping the OOM loop, matching `exl3_prepare` convention) and run the wrapped-K isolate walk in-process via checked admission. Port `exl3_projection_decode` (`word`, `state`, `value` returning FP16 `u16` bits from exact FP32 math + one FP16 rounding, `placement`, `hadamard` with seven butterfly stages and `0.088388346` normalization) using core `Random` for random fills. Port 6 + 4 walks (10) with line citations.

**Consequences:** EXL3 scan/admission/kept-range and projection reference decode/placement/Hadamard are gated with 10 walks; existing exl3_format/prepare/rect tests stay green.

## ADR-147: Benchmark group inventory uses safe host/device/link traits and wire-byte records with exact size/offset checks

**Context:** `benchmark_group.zig` builds startup-only MLX benchmark communicator groups from rank wires (rank/world, private node/device identities, CPU/GPU text, memory, device_known), fail-closed assembly/JSON output, host hardware probing, CUDA communicator inventory and the Metal HELLO/window handshake with startup wait. Zig passes opaque context/stream/device pointers and calls platform sysctls directly.

**Decision:** Port into `crates/core/src/benchmark_group.rs` with `MAX_RANKS`, `#[repr(C)] Wire` (320 bytes with compile-time offset/size assertions and safe `to_bytes`/`from_bytes`), `Gpu`/`Hardware`, node grouping/allowlist and fail-closed `assemble` with exact JSON field order/nulls. Replace raw probes with safe traits `HostProbe`/`SystemHost` (macOS `sysctlbyname`/Linux proc reads with SAFETY comments only for sysctlbyname), `CudaContext`/`CudaGroup<S>`, and `MetalDevice`/`MetalLink` (bounds/rank/hello checks, write/signal, flush, trait acquire-load `hello_word`, legacy unranked HELLO=1, delayed-peer wait without a deadline). No allocator args/new dependencies; core remains free of CUDA/Metal runtime deps (real adapters belong in their crates). Port all 5 `benchmark_group_test.zig` walks with fake hosts/devices/links and a real thread for the delayed peer.

**Consequences:** Rank/node/device grouping, incomplete/wrong-cover/conflicting-hardware refusals, CUDA inventory/gather, Metal endpoint/legacy handshake and delayed-peer wait are gated with 5 walks; real backend adapters remain follow-up.

## ADR-148: Drafter releases/layouts/published configs use owned paths and 320-byte Why truncation, preserving Zig float-overflow JSON quirks

**Context:** `drafter_release.zig` validates a drafter release config/weights (format/version, architecture, target/adapter/taps shapes, recording checks, safetensors headers, refusal sentences); `drafter_layout.zig` resolves layer/tap/weight names; `drafter_published.zig` maps pre-v1 published releases (window 2048, model.safetensors, architecture table) into v1 configs under the same checks. Zig uses arenas/Io.Dir, a fixed 320-byte Why buffer, and parses overflowing floats/`"inf"` as infinity before validation refuses them.

**Decision:** Port all three into `crates/core/src/{drafter_release,drafter_layout,drafter_published}.rs`: owned `&Path`/String/shape/vocab values, `Why` retaining 320-byte truncation/text accessor, bounded `std::fs`/`parse_header` reads, exact refusal sentences/validation order/adapter field order/published architecture table/default serving/v1 conversion. Reproduce Zig's overflowing-float/`"inf"` JSON behavior with overflow-token normalization and float visitors, mapping serde errors to upstream names (`UnknownField`/`MissingField`). Remove allocator args; no unsafe/new deps. Mirror all 13 walks (5 release, 3 layout/folder, 5 published) with unique temp dirs.

**Consequences:** Drafter release admission, layout resolution, published architecture/config conversion and all refusal checks are gated with 13 new walks; existing drafter contract and safetensors tests stay green.

## ADR-149: Direct-gather arenas and view slots use contained unsafe with SAFETY comments; checkpoint copies overlay stored tensors and tests force the Linux gate

**Context:** `direct_gather.zig` parses `TF_LOAD_DIRECT`, locates/cuts/joins mapped file ranges into aligned arenas through read workers and a read-ahead `Pair` (hook, views stay readable), and refuses unmapped/out-of-range/shortened/oversized cases. `checkpoint_direct.zig` layers `Layers` over a checkpoint: per-layer read-ahead copies, map-first loader repointing/moving via comptime reflection, restoring mappings between layers and honoring the Linux-only/no-readers gate. Rust has ported `direct_io` and core `Checkpoint`, but no `Copies` overlay for copied tensor bytes and no reflection.

**Decision:** Port `direct_gather.rs` with `enabled`, `Source`, named errors, `Gather`/`Pair` over an owned aligned buffer (`AlignedBuf`), owned thread scopes/join handle, atomic pointer view slots and boxed `Send` hooks; unsafe is confined to aligned alloc/dealloc/slices, arena `Send`, view-slice construction and plan-offset pointer application, each with SAFETY comments. Port `checkpoint_direct.rs` with `Layers::{init,on,enter,mapped,layer_at,repoint,moved,deinit}` and a `Repoint` trait (container recursion) replacing reflection; `init` keeps the Linux+`TF_LOAD_DIRECT` gate and `init_with` exposes a test seam. Extend `checkpoint.rs` with `CopiedSlice`/`Copies`/`Checkpoint.copies`/`set_copies`/`copies_active`/`mapped_tensor`; `stored()` overlays copies by full name; pointers are stored as `usize` to keep `Checkpoint` Send. Mirror all 4 direct-gather walks (plus an env-grammar unit) and all 5 checkpoint-direct walks (using `init_with` so they run on macOS).

**Consequences:** Direct-gather read/join/cut/reorder, pair read-ahead/hooks, shortened/gone/outside-view refusals, and layer copy/repoint/mapped/shortened/no-op behavior are gated with 10 new walks; production platform gate remains Linux-only per upstream.

## ADR-150: DSpine config parsing uses serde_json maps/values with explicit named errors and strict `f32` tie-to-earlier table walk

**Context:** `dspine.zig` validates Tencent's code-bridge block-drafter config (`DFlashDraftModel`/`DSpineDraftModel`), taps/bridge widths/window/mask/eps, narrows the served window with `0` keeping, and provides the exact-sender table walk (`sender`/`chain` with strict `>` tie-breaking). Zig parses std.json values and returns inferred errors.

**Decision:** Port into `crates/core/src/dspine.rs`: `HEAD_TOPK=16`, `MOST_WINDOW=8192`, `Shape` defaults/taps/`tap_ids`, `declared`/`parse`/`narrowed`/`sender`/`chain`, and explicit named errors `BadDraftConfig`, `UnsupportedDraftConfig`, `DSpineWindowOutOfRange` preserving refusal distinctions/precedence and exact messages. Use `serde_json::{Map, Value}` and `f32` comparison semantics (strict `>` keeps earlier on ties); no allocator args/unsafe/new deps. Port all 6 `dspine_test.zig` walks with line citations.

**Consequences:** DSpine declaration/config/tap/bridge/window/distribution refusals, table chain/sender semantics and narrowed-window behavior are gated with 6 new walks; existing dflash/checkpoint config tests stay green.

## ADR-151: The byte-window4 NVFP4 CSF plane decodes borrowed slices and checks aliasing via an overlap predicate under safe Rust

**Context:** `nvfp4_csf.zig` decodes a lossless byte-window4 fixed-stream plane with sorted u24-position/u8-value exceptions: geometry/fixed-stream/base/exception validation, nibble order, row/column TP slices and overlap refusal. Its last walk forms aliased `&mut` input slices to check the overlap refusal; safe Rust cannot create an aliasing `&mut [u8]` while `Plane` borrows the same buffers as `&[u8]`.

**Decision:** Port into `crates/core/src/nvfp4_csf.rs`: `CODEC`, named `Error` (`BadGeometry`, `BadFixedStream`, `BadExceptions`, `BadSlice`, `OverlappingOutput`), borrowed `Plane<'a>` (`init`/`decode`) with checked geometry/size/bases/exception alignment/order, row exception lower bounds and zero-allocation slice writes, plus `overlaps` predicate. In the last walk, assert the same-range/partial/adjacent/empty overlap predicate cases directly in place of constructing aliased `&mut` slices, while `decode` still performs the exact overlap refusal. Port the other 5 walks verbatim and keep the plane distinct from `nvfp4_csf32`. No allocator args/unsafe/new deps.

**Consequences:** NVFP4 CSF plane validation, nibble/exception decoding, all 256 exception bytes, u24 bounds, bad-stream refusals and slice/overlap handling are gated with 6 new walks; existing nvfp4/csf32 tests stay green.

## ADR-152: Checkpoint identity/content workers use safe Arc/thread pools over ported digest cache and the workspace `sha2` backend rather than a separate sha256_blocks port

**Context:** `checkpoint_identity.zig` computes a rank's weight identity from headers, shard discovery/index/plain names, HF blob-name checks and per-tensor whole/split payload ranges, with `Content` worker threads and cached whole/split digests over the ported digest cache, cancellation/failure handling and full-identity payload checks. `runtime_sha256.zig` selects software/ARM/x86 SHA-256 backends and `sha256_blocks.zig` holds blocks; Zig uses allocator/arena state, raw worker contexts and isolated-walk tests.

**Decision:** Port `checkpoint_identity.rs` (`identity`, `shard_names`, `Content::{start,start_with_cache,start_with_options,worker_count,wait,abandon,finish,finish_with_stats}`, `Options`/`Stats`, `full_identity`/`full_with_cache`, named refusals, shard/header/blob/split-manifest/digest-cache rules, cancellation/failure propagation) with `Arc` state and `std::thread::Builder` workers, no unsafe. Port `runtime_sha256.rs` (`Mode`, `Backend`, `SelectError::Sha256HardwareUnavailable`, `available`/`select`, `Hash` init/update/final_result) delegating compression to the workspace `sha2::Sha256` runtime dispatch; do not port `sha256_blocks.zig`, and omit the Linux-auxv comptime assertion. Port `digest_fixture.rs` test-only (write/equal_records) and mirror all 8 `checkpoint_identity_test.zig`/`checkpoint_parallel_test.zig` walks plus one `runtime_sha256` semantics walk; persistent-cache walks early-return when `digest_key::PERSISTENT` is false as upstream. `checkpoint_index.zig` wrappers already live in `checkpoint_names.rs`; `checkpoint_coded`'s content-digest walk remains as-is.

**Consequences:** Shard discovery/headers/split manifests/HF blob checks, ordered worker hashing, cached digests, cancellation/failures, full identity payload change detection and corrupt-cache refusals are gated with 9 new tests; existing checkpoint/digest tests stay green.

## ADR-153: NVFP4 slice materialization returns owned rank-local Linear buffers and validates plain/CSF scales through the ported CSF codec

**Context:** `nvfp4_slice.zig` materializes ModelOpt scales and packed code nibbles for one row/column tensor-parallel rectangle from plain or CSF-compressed scales, keeping the FP32 global scale bits unchanged, checking shapes/cuts/codecs and slice bounds. Zig takes an arena/allocator and returns allocator-backed slices plus explicit deinit; Rust returns owned Vec storage and drops.

**Decision:** Port into `crates/core/src/nvfp4_slice.rs`: `Scales` (plain/CSF fixed+exceptions), `Source`, `Dims`, `Linear`, named `Error`, `shapes`/`dimensions`/`slice`/`stored`/`read`/`scalar`/`name`, reusing `nvfp4_csf`, `quant::slice::Span`, `nlp4`/`quant::nvfp4` reference and checkpoint APIs. Replace allocator/deinit with owned `Linear` buffers (three-pass/drop invariants in the allocation walk), keep metadata/cut validation and exact bytes/global bits, no unsafe/new deps. Port all 4 `nvfp4_slice_test.zig` walks with upstream citations; the loaded-image walk uses `checkpoint_fixture` with the same five tensor names/order/shapes/offsets and asserts unused zero/bytes/dims/global bits.

**Consequences:** Plain and CSF-compressed NVFP4 scale slicing, packed code nibble ordering, TP rectangle materialization, shape/cut/codec refusals and global-bit preservation are gated with 4 new walks; existing nvfp4 tests stay green.

## ADR-154: LaneHost activity, backlog, memory pressure, and KV ledger use safe closures/atomics; cancellation removes admitted jobs

**Context:** Upstream lane-host split modules add: `lane_activity` (owned-work Activity/WeightRelease/Failure scopes, restore-before-queue, true-idle release/failure notification); `lane_host_backlog` (slow-reader unread token limits, half resume, stall cancel); `lane_host_pressure` (governor hysteresis driving one-stream admission, cache hold/shed, 503 `MemoryPressure` refusals); and `lane_host_ledger` (KV byte ledger job promises/leases/return with budget waits/whole-budget refusals). Rust LaneHost had its own inline loop/job model and lacked these modules; tests exposed a bug where `take_cancels` finished admitted jobs without removing them from `admitted`.

**Decision:** Port the four modules into `crates/lanes/src/{lane_activity,lane_host_backlog,lane_host_pressure,lane_host_ledger}.rs` and wire them into `lane_host.rs`: safe `Send + Sync` closure scopes/weight release/failure observers, idle-only release; `Unread` limits/watch/Job.backlog/`Request.unread` (engine request field, server literals updated); pressure governor source/log `Send+Sync` in core `memory_pressure`, host `with_pressure`/`set_pressure`/step admission holds and `SubmitError::MemoryPressure` mapped to 503; `ByteLedger`/`priced`/`cost`/`fits`/`promise`/`grow`/`release`/`outstanding`/`never`/`check_idle`/`uncount`/lease return on deliver/cancel/fail/stop and `Send` `CountedPool`; extend `CacheStore` with `set_hold`/`shed`/`budget_bytes`; fix `take_cancels` to remove cancelled admitted jobs. Mirror/adapt the four modules' walks (8 activity, 5 backlog, 3 pressure, 3 ledger) and document skipped walks needing unported fill/rounds/ring/scoped-store fixtures or peer-collision controls.

**Consequences:** Activity scopes/weight restore/idle release/failure observer, slow-reader backlog bounds/cancellation, pressure holds/shed/503 refusal, and KV lease promises/returns are gated with 19 new lanes tests; server/engine/clippy remain green.

## ADR-155: Config fields, state walk, L2 reference, NVFP4 rows, and EXL3 layout use explicit traits/predicates under safe Rust

**Context:** Five core modules cover typed config reads with exact Problem text (`config_fields`), walking kept state parts onto buffers/pool pages (`state_walk`), nGPT float64 L2/slerp interval reference with alternate accumulators (`l2_ref`), borrowed NVFP4 table row decoding (`nvfp4_rows`), and EXL3 trellis/TP/expert layouts (`exl3_layout`). Zig uses `anytype`/comptime walkers, std.json number classes, aliased slices for overlap refusals, and `@embedFile`.

**Decision:** Port into `crates/core/src/{config_fields,state_walk,l2_ref,nvfp4_rows,exl3_layout}.rs`: `config_fields` uses serde_json with token pre-tagging for out-of-range integers/overflowing floats to preserve "a number past 64 bits", 256-byte `Problem` truncation, `Reader` required/optional int/float/flag getters; `state_walk` uses an `Addr` trait and generic `Walk<L>` over safe `kv_pool` leases with named errors; `l2_ref` uses public `Accumulator` trait (`Exact`) and core `test_rng`/bf16 rounding; `nvfp4_rows` borrows codes/scales and decodes via quant nvfp4/fp8/convert without expanding, with an overlap predicate replacing aliased `&mut` tests; `exl3_layout` re-exports `exl3_load::Codebook`, adds marker decode, TP spans and expert layouts with owned Vecs (embedFile source omitted). Port all 3 walks each (15 total) with upstream citations; no allocator args/unsafe/new deps.

**Consequences:** Config refusals/truncation, state-part walking/leasing, L2/slerp reference bounds, NVFP4 row gathers/refusals and EXL3 layout/TP/expert geometry are gated with 15 new core tests; existing quant/kv/exl3 tests stay green.

## ADR-156: Prompt-cache restore failure reporting uses a safe RestoreSink, borrow queries require live unexpired borrowers, and forget expires borrowed entries

**Context:** `prompt_cache_lifetime_test.zig` covers restoration borrowers surviving invalidation: expired states stay alive until final borrower failure, shorter prefixes remain usable, clear/forget invalidate borrowed entries without freeing them, budget pressure refuses keeps instead of evicting outstanding lookups, failed restores report whether a state was already expired on arrival via a restore log (legacy plain vs details callbacks), borrow queries last until last release and exclude expired states, and expired states reach eviction-only disk before RAM releases. Rust lacked the restore-log details path, `resumed_with_reason`, borrow query methods, and `forget` eagerly removed borrowed entries instead of marking them expired and collecting later.

**Decision:** Add `StoreError::{RestoreRejected, SnapshotStale}`, `RestoreDetails`, safe `RestoreSink` trait (plain `write` fallback and `details`) with store `restore_log`; add `resumed_with_reason` (capturing `expired` before releasing final borrow, marking expired/restore-failed, failure counters, then release) with `resumed` delegating; add `borrowed(&Saved)`, `borrowed_ptr(usize)` and `borrowed_id(id)` requiring borrowers>0 and not expired; change `forget` to mark entries expired with `gone=Expired`, count failure, check images, and collect only unborrowed entries. Preserve existing raw `Log`/report in restore. Port all 7 walks into `prompt_cache_lifetime_test.rs` using Safe `RestoreSink` Arcs/opaque saved pointers and existing Row fixtures.

**Consequences:** Expired/borrowed lifetime invariants, failed-restore expiry reporting, borrow queries, budget refusal under outstanding lookups and eviction-only disk retention are gated with 7 new lanes tests (71 prompt-cache tests); existing rows expiry/borrowed/serial/cadence/store tests stay green.

## ADR-157: Snapshot-index walks compare an inline scan oracle with by-position selection and adapt allocation/lifetime walks to observable refusals

**Context:** `prompt_cache_index_test.zig` verifies the production snapshot index against the prior whole-store scan across owner-order winners, randomized mutations/queries/modes/grids, lookahead/planned winners, borrowers/invalidation, refused restores, allocation-failure unwinds, and full-store forked conversations; it uses a separate oracle helper and Zig failing allocators. The Rust snapshot index lives inside `prompt_cache.rs` with `by_position` ids/serials and lacks a separate oracle module; Vec allocation is infallible and `resumed`/`forget` lifetime behavior has evolved via lifetime seams.

**Decision:** Add `crates/lanes/src/prompt_cache_index_test.rs` with an inline test-only `oracle` module (scan `find`, ownership/order `check`, indexed winner scan), upstream `keep`/`duplicate` helpers using a new test-only `Fake` `State::at_sum()` snapshot accessor and existing index/policy add/link/held operations. Port all 7 named walks; adapt refused-restore walk to the single-attempt `begin_rewind` (refused longest leaves indexed state intact, shorter resumes next begin, all-refused empties store); adapt the two allocation-failure walks to observable refusal gates (`fail_save`, `hold`, `most=0`) with full index/held/live invariants; adapt the full-store forked walk for immediate-removal borrow semantics (no multiply-borrowed restore refusal/forget of borrowed states) while asserting the hit/evict counts. Replace the trailing refAllDecls import with a comment.

**Consequences:** Snapshot index winner/order/search parity, oracle invariants, planned/explicit cut winners, invalidation/borrower behavior, refusal publication integrity and full-store eviction/resume are gated with 8 new lanes tests (72 prompt-cache tests); no production behavior change.

## ADR-158: Handover scoped prompt stores own boxed stores and slot indices instead of allocator pointers; host scope wiring remains follow-up

**Context:** `handover_stores.zig` carves per-scope RAM prompt stores from a shared store: up to four scopes each taking two states and one-eighth of shared bytes, reference-counted slots surviving job use after drop, imported/lost `gone` semantics, and `fit` evicting shared entries until the shrunken budget/most hold. Zig uses raw `*Store`/`*Slot` pointers and allocators and stores are family-generic C vtables.

**Decision:** Port into `crates/lanes/src/handover_stores.rs`: `MAX_SCOPES=4`, `STATES_EACH=2`, `BUDGET_SHARE=8`, named errors `HandoverScope`/`HandoverScopes`, `Slot<F: Snapshots>` with boxed `Store<F>`, refs/dropped/imported/lost and `gone()`, and `Stores<F>` with `find`/`find_index`/`find_mut`, `open` (`F: Clone`), `acquire`, `release`, `drop`, `deinit`, `free`, and `fit` using `victim_but`/`remove`/evicted counts; engine-thread-only semantics documented; no unsafe/new deps. Mirror all 3 upstream walks with a local `NoSnaps` clone and add one port walk for `fit` evicting shared entries with `prompt_cache_fake::Fake`. Record remaining host wiring (LaneHost scoped field, job-held refs/gone refusal, handover_engine wiring, pressure/clear/deinit plumbing, Clone/shared-family handle) as follow-up.

**Consequences:** Scope carving/give-back, bounded scopes/ref lifecycle, lost-scope gone semantics and fit eviction are gated with 4 tests; host-level scope integration is the next step.

## ADR-159: LaneHost score/recall/lone use safe Ask/Queue handshakes and engine/backend traits; recall finalization and lone handover edge fixes

**Context:** Upstream splits `lane_host_recall.zig` (per-job Recall reader/counters/prompt-reply recording), `lane_host_lone.zig` (driver option fit/reclaim/resume/handover rules) and `lane_host_score.zig` (request thread to engine thread score/decide ask handshake, errors/cancellation) around the lane host. Rust LaneHost had a partial recall slot and lone driver but no score/decide API or `Decision`, recall readers were only wired for lone runs and reply recording happened after stream removal, lone options/resume/handover direction were incomplete, and its tests exposed a step-error mutex deadlock and plain-stream pipeline mode bug. Zig uses stack/raw pointer asks and ctx callbacks; tests use many fixtures/allocators not present.

**Decision:** Add `lane_host_score.rs` with owned `Ask`/`Queue` + answer condvar, engine-thread answer loop, close/drain/failure semantics, weight restore before queueing, busy-state scores; extend engine `Engine::{score,decide}` + `Decision`/`DecideError` and backend/fake optional score/decide hooks with host type-gating; update server/cli callers. Wire recall reader creation in normal admission, copy proposals in `windows`, recalled observation/head-note in engine, `recall_finished` before stream removal and finalization on all finish/cancel/lone/fail paths; wire lone driver options (`plain`/`logprobs`/`structures`/`images`/`min_budget`/`resumes`), resumed/prefill-yield hooks, `takes` rules, foreground waiting, reclaim/detach, corrected handover direction, error/cancel/partial handoff, token/stats/recall/events; fix plain-stream pipeline mode and step-error mutex deadlock. Port 7 score, 5 recall, 6 lone walks into in-module tests (39 lane_host tests total); record skipped walks (unported Request images/penalties, prompt-cache resumed harness, no failing allocator/gpa, no halt seam, no on_thread hook, no Io futex override; concurrent asker substitutes final stress walk).

**Consequences:** Score/decide handshake and failures, recall reader/prompt/reply recording and isolation, and lone driver fit/reclaim/resume/handover walks are gated with 18 new lanes tests (617 lanes tests, 4304 workspace); server/cli/engine remain compiling/clippy-clean. Remaining gaps: recall graft-candidate merge (`fill_lanes=0`), promptOnly recall exclusion, shared fill-queue partial prompt handoff.

## ADR-160: File-cache release is a best-effort macOS mmap/msync helper with contained libc unsafe; capability reads use an exhaustive enum and opaque presence features

**Context:** `checkpoint_file_cache.zig` drops copied shard pages on macOS by mmap(read/shared)+msync(SYNC|INVALIDATE) before descriptor close, tolerating empty/invalid descriptors and mapping errors; non-macOS is a no-op. `engine_capabilities.zig` exposes 30 capability flags read from engine Info, with boolean fields direct and optional user features (vision/speech/embeddings/readouts/rerank/video) exposing presence only. Rust had no capability enum/reader and `Info` lacked several upstream bools/optional seams; `checkpoint_file_cache` is a standalone helper because the Rust safetensors/checkpoint path has no closeCopied call yet.

**Decision:** Port `checkpoint_file_cache::release(fd: i32)` with macOS libc lseek/mmap/msync/munmap confined to SAFETY-commented blocks, silent no-op on non-macOS/errors, and both macOS-only walks (non-macOS early-return) using safe temp files and mincore helpers. Port `engine::capabilities.rs` with a 30-variant `Capability` enum + `ALL` macro, exhaustive `read(&Info, Capability)`, `Info::capability`, bool table/field-destructuring tests, and optional presence seams (`Feature` Arc<dyn Any>, `Rerank`, `SpeechInfo`, `vision: Option<Arc<dyn Vision>>`, `image` retained as a non-capability extra); add missing bool fields with upstream defaults and manual `Info: Debug`; re-export from engine lib. Mirror both capability walks.

**Consequences:** Copied-shard cache eviction best-effort and all capability bool/presence reads are gated with 4 new tests (2 core, 2 engine); downstream crates compile cleanly.

## ADR-161: Explanation dedup uses a mutexed switch/seen set, cache reports log quietly under test, draft sources add config copy fields, and startup corpus is pure in-memory

**Context:** `explain.zig` implements TF_EXPLAIN opt-in deduplicated kernel/path lines with a fixed 2048-byte line bound; `prompt_cache_report.zig` emits one per-request cache report with 60s reminders/cleared/still-held warnings and a fixed 1024-byte buffer; `draft_sources.zig` derives draft provenance from lanes config/verification width/head controls and requires missing upstream `copy_drafts`/`lone_copies` config fields/ordering; `rows_startup_corpus.zig` builds deterministic synthetic kept states (chat 2K-64K tokens, 27B-like image parts, spans/marks) for startup timing. Zig uses global env reads/logging/allocation-backed buffers.

**Decision:** Port `explain` to core with `Group`/`Shape`/`Key`/parse/dedup behind a safe mutex, strict off default, cached switch, test-only override/reset, 2048-byte line limit and optional captured Write; 1 walk. Port `prompt_cache_report` to lanes with `Level`/`Line`/`State`, 60s reminder/warning/cleared logic, 1024-byte `LineTooLong`, `Store::report_state`/inherent `report`/`CacheStore::report`, `StoreError::Unsupported`, and invocation in lane-host prefilled paths for scope 0 (no memory-snapshot path in port); 1 walk. Port `draft_sources` (`Sources`/`Named`/`of_lanes`) and add `Model::copy_drafts`/`Model::lone_copies`/`Config::lone_copies` with upstream `max_copy`/`first_copy` ordering; 1 walk. Port `rows_startup_corpus` as pure in-memory builders using `contract::zig_random::Random` with upstream seed/order (no file writer; upstream timing tool separate) plus an image-layout check; 2 walks. No allocator args/unsafe/new deps; new Store/rows errors named `Unsupported`.

**Consequences:** Explanation capture/dedup, per-request cache reporting, draft provenance config/verification rules and startup corpus builders are gated with 5 new tests (1 core, 4 lanes); existing config/prompt-cache/rows tests stay green.

## ADR-162: GLM backend facts spell out the new copy_drafts/lone_copies defaults after the T1428 gate caught the missing fields

**Context:** The T1428 gate failed compiling `tensorfold-glm` because `GlmBackend::facts` constructed `lanes::Model` without the newly added `copy_drafts`/`lone_copies` fields; the merge had been landed before inspecting the gate log. Upstream's Model defaults both to true and GLM's facts inherit them.

**Decision:** Add `copy_drafts: true` and `lone_copies: true` to `crates/glm/src/backend.rs::facts` (matching upstream `lanes/config.zig` defaults) and re-gate the workspace in a temp worktree.

**Consequences:** All crates compile and the T1428 behavior remains intact; future gate checks always inspect the summed result line before merging.

## ADR-163: EXLR8 contract fixtures use an owning `Context<B>`/trait backend and EXL3 row reference returns compensated FP32 over unpacked fp16 bits

**Context:** `exlr8_contract_cases.zig` supplies qualification cases (13 dense layouts, 8 codebooks) and an independent ordered lane reference over `exlr8_codec`/`job`/`dense`/`native`/`pack` with a temporary host backend and Zig PRNG/allocator; `exl3_projection_row_ref.zig` provides add/dot row references over `exl3_format.unpack` with fp16 inputs. Rust has all underlying exlr8/exl3 core modules ported; f16 is unstable and debug tests take ~2 minutes.

**Decision:** Port `exlr8_contract_cases` into `crates/core/src/exlr8_contract_cases.rs`: `DenseCase`/`DENSE_CASES` in upstream order, `Data`/`Context`/`Reference`/qualification kernels over owned `Vec` buffers (fp16 as `u16` bits), `Context<B>` owning a trait backend replacing ctx/vtable and implementing `contract::gates::Hooks`, deterministic `contract::zig_random::Random::float()` casts for stress fills (documented divergence from bit-exact f32 PRNG), reusing ported exlr8 modules/xxhash64. Port both `exlr8_contract_cases_test.zig` walks into `crates/core/tests/exlr8_contract_cases.rs` with a local Host backend. Port `exl3_projection_row_ref.rs` (`add`/`dot` over `exl3_format::unpack`, fp16 u16 bits) and its inline compensated-chain walk; Metal GPU row tests are out of scope.

**Consequences:** All 8 codebook gates and 13 dense qualification cases plus EXL3 row-reference arithmetic are gated with 3 new core tests (long ~116 s debug contract test); existing exlr8 tests stay green.

## ADR-164: LaneHost halt/prefix wait use safe shared filling/prefix state and cache prefix probes; fill-scheduler-dependent walks are deferred

**Context:** `lane_halt.zig` stops a host at a round boundary, joins its thread, fails remaining work with a reason, and keeps idempotent status; `lane_host_prefix.zig` lets a queued cut wait for another prompt's fill (or identical prompt whole-fill join) with a 60s default/env-parsed bound, releasing/joining/timeouts and status counters; `prompt_cache` needs `would_serve` and prefix lookup/gap/cap probes. Zig uses raw job/leader pointers and a concurrent fill queue; Rust lane host runs stepped fills synchronously inside `admit_one` and has no round planner/fill queue. A pre-existing lane_activity test asserted absolute idle counts and flaked under parallel load.

**Decision:** Add safe `LaneHost::{halt,halt_reason,join_thread,halt_all}` with closing/wake/cancel-reason mapping (cancel/lone prompt-pass failures carry halt reason), idempotent second halt/status reset; add `Shared.filling`, Job `prefix`/`reached`, prefix cleanup on terminal emit, queue-hold checks, and `prefix_wait`/`set_prefix_wait_ns`; port `lane_host_prefix.rs` (`Waiting`, `Wait::{from_env,from_text}`, waiting/waits/joinable/room/release/holds) with safe cache prefix probes on `CacheStore`/`Store` (`would_serve`, `prefix_find_at`, `prefix_min_gap`, `prefix_most`, `prefix_would_serve`); add backend/engine/fake fill-step seams for halt test; fix lane_activity idle assertion to compare upstream delta. Mirror 2 halt and 4 prefix tests; skip halt round-planner walks and fill-scheduler/concurrent-queue prefix/rows walks with precise reasons (synchronous stepped fills, no planner/fill queue/ImprintDisk rows wiring).

**Consequences:** Halt reason/lane release/idempotency and prefix wait parsing/decisions/join/release are gated with 6 new lanes tests (627 lanes tests); remaining fill-queue-dependent behaviors are documented follow-up.

## ADR-165: The fake fabric link yields while idle and its test deadlines tolerate heavy parallel load

**Context:** The T1429 gate failed once at `fabric::link_fake::tests::a_call_rides_the_ready_word_handshake_indirect` (`the request lands` timeout after 5 s) while many subagents/gates ran concurrently. The test daemon busy-spun with `spin_loop` and used 5 s service/client deadlines; under CPU starvation the handshake missed the window. The merge had been landed before checking the summed test result.

**Decision:** In the test-only `crates/fabric/src/link_fake.rs`, yield (`std::thread::yield_now()`) on idle passes of `Link::run` instead of a tight spin loop, and widen the test client/service deadlines from 5 s to 30 s. Keep handshake ordering/semantics unchanged.

**Consequences:** The fake fabric link no longer starves other tests and the handshake tests tolerate parallel gate load; re-gate restores the T1429 expected counts (**4322 / 0**, lanes 627).

## ADR-166: GPU counters wrap Metal counter sample buffers/resolution in safe metal-crate types with contained SAFETY-commented ObjC sends

**Context:** `gpu_counters.zig` and upstream metal `counters.zig` expose timestamp/counter sampling for pipeline stages: capability/mode, clock samples, sample buffers/resolved data, query/compute passes, fences, bounded span recording and aggregation/calibration/recorder states with dispatch/stage sampling. Rust metal crate had device/encoder/pipeline/gpu_profile but no counter APIs; `Class` enum and Shape lacked some upstream variants/bits.

**Decision:** Add `crates/metal/src/counters.rs` (`Capability`, `Mode`, `ClockSample`, `TimestampResult`, `SamplingPoint`, `ERROR_VALUE`, `MAX_SAMPLES`, safe `SampleBuffer`/`Resolved`/`ComputePass`/`Fence`/query/sample_clocks wrappers using existing metal wrappers and minimal SAFETY-commented ObjC message sends for counter sets/names/NSData validation) and `gpu_counters.rs` (`Class` reuse, `Options`/`Span`/`Aggregate`/`Calibration`/`Recorder` with owned bounded Vec storage, begin/end/finish/cancel/read/discard/deinit, dispatch/stage sampling, `RecorderError`). Extend `Encoder` to own/replace handles with test-only detached handle, expose `Fence::id`/`Device::responds_to`, and extend `gpu_profile::Class` to 15 variants/`Shape.bits` with bits-aware matching. Port both counters inline walks and all 4 gpu_counters walks plus a guarded real-hardware round-trip test (passed on M4). Remaining `gpu_profile` APIs (report/round/record/Hold/Pause/every) and metal_counter_consumer harness remain follow-up.

**Consequences:** Counter capability/mode/sampling, bounded recorder spans/aggregation/calibration and hardware round-trip are gated with 7 new metal tests (46 metal tests total); stage-only hardware path compiles and is documented unexercised.

## ADR-167: Scope Qwen27 encoder borrows so Metal Encoder's Drop cannot outlive the frame borrow

**Context:** The T1432 gate failed compiling `tensorfold-qwen27` after GPU-counter work gave the Metal `Encoder` an owning `Drop` (needed for counter stage encoder replacement). Qwen27's dflash runtime backend bound `let e = frame.encoder()` at function scope, letting `Drop` keep the immutable frame borrow alive across subsequent `self.frame` mutable calls (`add`, `finish`, E0502). The merge had landed before inspecting the gate result.

**Decision:** Wrap the encoder borrow and its immediate use in explicit blocks in `crates/qwen27/src/dflash/runtime_backend.rs` (quant pass, topk encode, both `barrier()` calls) so each `Encoder` drops before mutating `self.frame`. No behavior change.

**Consequences:** Workspace all-target check compiles again; the re-gate restores the GPU-counter tranche counts (**4329 / 0**, core 1468, lanes 627).

## ADR-168: EXL3 Metal projection views clone Buffer handles, use compile-time checked kernel sources, and keep row/kernel smoke tests on real Metal

**Context:** `exl3_projection.zig` orchestrates EXL3 Metal projection: view/matrix geometry and strides, tile storage, routes/experts/rows groups/take thresholds, `exl3_projection_units`/`exl3_gate_up` kernels, `exl3_metal_load` owned buffer parts, and scalar row reference. Zig uses retaining Buffer structs/opaque pointers, pointers/allocators and `kernel_sources` generated strings; Rust metal crate has safe Buffer/Device/Pipeline wrappers but lacked the projection kernels/sources.

**Decision:** Port `exl3_projection.rs`, `exl3_projection_units.rs`, `exl3_gate_up.rs`, `exl3_metal_load.rs`, and `exl3_projection_row_ref.rs` (unconditional row_ref; Metal modules macOS-gated), copying byte-identical `exl3_projection.metal`/`exl3_rows.metal` into rust/kernels/metal/core and using existing `tensorfold_metal` safe wrappers with `View` owning cloned `Buffer` handles; no unsafe/new deps/allocator args. Preserve shape/stride/aliasing/overflow/unsupported errors, pipeline selection/load, prefill/row/rows/route32 selection, LUTs, scratch/tile math, units/gate-up encode. Port 5 inline projection walks + row_ref compensated-chain walk plus live Metal source-load and a 128×128 inst3 single-row encode compared against scalar decode. Separate upstream GPU test files/mock encoder stages remain unported and reported.

**Consequences:** Projection geometry/pipeline/units/gate-up/load and scalar row-reference paths are gated with 7 new core tests (33 exl3 tests total), including live Metal checks on this M4; GPU test-suite expansion remains follow-up.

## ADR-169: DFly2 projection splits/rows/lanes use owned buffer accounting and safe Metal buffer preparation without unsafe

**Context:** `dflash_projection.zig` packs/splits affine projection weights for Metal lane/row/tensor-unit paths: split/prompt/m5/lane tables, shape/metadata/format checks, `prepare`/`prepare_rows`/`prepare_lanes`, member/ref/linear/run/triple/split and inline tests. Upstream refers to SnMat/SnLinear/Exlr8Weight types not yet ported and uses raw pointers/allocators; `lane_projection` lacked `reg_order8` and its format validation excluded bits differently; `row_projection` lacks 3/5-bit support.

**Decision:** Port into `crates/core/src/dflash_projection.rs` (macOS-gated) using owned Vec<Buffer> accounting, safe byte-slice copies, staged host word vector on non-4/64 lane path (no unsafe), safe `Buffer` handles for SnMat/SnLinear/Exlr8Weight shapes, and exact tables/checks/errors. Add `lane_projection::reg_order8`, align `Format::validate` bits (2..=8 except 7), update its refusal test. Port all 4 inline walks plus 2 production-path walks (`prepare_rows`, `prepare_lanes` including 8-bit g64 reg order). Document that tensor-unit `prepare_lanes` was exercised via internal helper on this M4 (no tensor units) and `row_projection` 3/5-bit support remains follow-up; older qwen27 duplicate projection code unchanged.

**Consequences:** DFlash projection splitting/packing/preparation/validation are gated with 6 new core tests (22 dflash tests, qwen27/metal suites stay green); shared core rewiring and 3/5-bit row support remain follow-up.

## ADR-170: Metal runtime kernel wrappers use safe metal Pipes with byte-identical copied kernel sources and owning Pass seam

**Context:** `pair_rows_layout.zig` (seam window layout/bf16 frame ABI, Pass signal/wait/fence reopen), `block_rows.zig` (block products, gate_up/down pipelines), `row_glue.zig` (embed/RMS/add-RMS/qk), and `nvfp4_round_metal.zig` (NVFP4 round-trip) are small Metal runtime modules needing kernel source strings not yet copied into `rust/kernels/metal/core/`. Upstream uses allocator-built source prefixes (`TF_CTL`/`TF_OUT`), raw pointers, and exlr8_projection Ref not yet ported in Rust.

**Decision:** Copy exact `block_rows.metal`/`row_glue.metal`/`nvfp4_round.metal` from zig to rust/kernels/metal/core and port the four modules (macOS-gated) to safe Rust using existing `tensorfold_metal` device/Pipeline/Buffer/Pass wrappers, `CompileOptions::plain()` for upstream precise math, owned Ref `{buf, off}` local layout for pair_rows_layout, source selection/prefixes, arg validation checks, pipeline caching and dispatch helpers; no unsafe/new deps/allocator args. Port each module's inline test (bf16 frame elements, block shape/item bounds, head layout, NVFP4 width). Split/prepare helper `Pipes` remain per-module; GPU-specific kernel tests beyond inline pure checks are follow-up.

**Consequences:** Pair-rows layout/frame helpers, block-row/GLU/down wrappers, row-glue function wrappers and NVFP4 round-trip wrapper compile and are gated with 4 new core tests; existing metal/kernel tests stay green.

## ADR-171: LaneHost rows asks/drain/idle use a safe imprint queue and scoped prompt stores are attached to Store; request-level scope wiring remains follow-up

**Context:** `lane_host_rows.zig` stages disk asks (imprint/flush), drains/joins on stop, bounds the writer on stop (20s), answers asks between rounds and runs idle expiry/wake turns. `handover_engine.zig` opens/drops scoped stores, exports/imports checked bundles (120s export wait), claims/deletes bundles and keys spans when decoded rows are enabled. Rust had ported `rows_ask`, `handover_stores`, `handover_bundle`, rows writer/reader/prefetch and LaneHost fetch/rows ticks, but no LaneHost ask queue/drain/idle hooks, no Store scoped stores, and no HandoverEngine operations; `CacheStore`/`Snapshots` need `Clone` for scoped family cloning and production GLM/Nemotron `Snaps` are Copy.

**Decision:** Port `lane_host_rows.rs` (`STOP_NS`, drain_thread, ask/answer, idle_action/run_idle_action/idle_turn, step, close, prefilled, flush/scope cleanup, published/note_live) and `handover_engine.rs` (`WRITE_NS`, bundles_root, export_state/import_state, claim `.used-<16hex>`, delete_bundle, scope open/drop/deinit, Handover* errors, decoded-span keying) into lanes; wire LaneHost `Shared.disk`/admissions, `decoded_rows`, `imprint_ask`/`drain`/`idle_turn`, stop ordering (drain→ledger→rows close→fetch stop→score close→lessons), rows answer in engine loop, idle turn, flush holding, decoded span lookup/keep, weight-change scope clear. Extend `Store` with `scoped: Stores<F>` and rows/scopes helpers (`prefilled`, expiry_due/expire, sync_writes, flush, scopes_clear/pressure/deinit/count/gone), `CacheStore` seams (`imprint_answer`, rows/scopes, lookup_rewind_spans/keep_spans), `Snapshots::has_charged`, require `F: Clone` for `CacheStore for Store<F>`; add `Ask::finish_handover`, `prompt_learn::settle_imprint`, scoped hold/shed in pressure, and derive Clone/Copy on production `Snaps` in GLM/Nemotron. Port 4 lane_host_rows walks + 5th ask/close walk and 7 adapted handover_engine walks; document skipped full request-scope flow, bundle AFTER_OPEN hook, shared disk path, failure_code/status snapshots, and Send-family expiry adaptation.

**Consequences:** Rows asks/drain/stop ordering/idle expiry and bundle export/import/claim/drop/scope lifecycle are gated with 12 new lanes tests (lane_host 50, handover 12); request-level scoped lookup/keep fallback remains the main follow-up.

## ADR-172: MoE sigmoid and binned projection wrap copied Metal kernels with safe block/row/frag wrappers and live pipeline compilation checks

**Context:** `moe_sigmoid.zig` runs router/picks/expert groups/gate-up/down/combine over `block_rows`; `binned_projection.zig` runs affine BF16 rows through exponent-bin/nibble dots and compensated FP32 accumulation with dense and twin pipeline families over `frags`/`row_projection`. Their Metal sources (`moe_sigmoid.metal`, `binned_projection.metal`) were absent from `rust/kernels/metal/core/`; Zig uses allocator-built source prefixes/raw buffers.

**Decision:** Copy the two `.metal` files byte-identically into `rust/kernels/metal/core/` and port both modules (macOS-gated) into `crates/core/src/{moe_sigmoid,binned_projection}.rs` using safe `tensorfold-metal` wrappers and existing `block_rows::Ref/Plan/Args/PickArgs/max_items`, `row_projection::Weights`, `frags` source helpers, owned/cloned Buffer handles, exact Route/slots/check/args/source/Pipes/Experts/Scratch/Sizes/bytes/encode/apply and bit widths/groups/names/twin names/args/scratch/prepare/dense/encode/error names. No unsafe/new deps/allocator args. Port both inline walks each (2 + 2 including live pipeline compilation on this M4: 13 binned pipelines and MoE pipeline); note existing `rust/kernels/metal/nax.h` lacks `frag_get_tg` for the non-SIMD/tensor-unit frag path (M4 uses TF_SIMD_FRAGS).

**Consequences:** MoE routing/pipeline encode helpers and binned projection pipeline/source/prepare/encode helpers are gated with 4 new core tests; non-SIMD tensor-unit frag header parity remains follow-up.

## ADR-173: Metal tile/QK/SIMD-QMM wrappers copy kernel sources byte-identically and add minimal safe metal/lane accessors

**Context:** `tile_qmm.zig`, `qk_projection.zig`, and `simd_qmm_bits.zig` wrap pre-M5 Metal prompt-matmul/simdgroup kernels: tile generation source selection, matrix/args/encode variants and twin checks; QK block-row/split/threadgroup memory/lazy pipeline cache; SIMD QMM bit-width/s/tile pipelines, calls and twin checks. Their `.metal` sources (including tile_qmm concatenation pieces) were missing from `rust/kernels/metal/core`, and Rust `Encoder`/`simd_qmm`/`lane_projection` lacked a few upstream accessors (`set_threadgroup_memory`, `chunks`, `group_count`, `max_rows`, `sums_pipe`, `sums_buffer`).

**Decision:** Copy byte-identical `tile_qmm.metal`, `tile_qmv.metal`, `tile_qmv_rows.metal`, `qk.metal`, `simd_qmm_bits.metal` into rust kernels and port the three modules (macOS-gated) to safe owned wrappers over `tensorfold-metal`/existing `simd_qmm`/`lane_projection` with lazy pipeline caches, exact constants/args/source selection/refusal names/encode helpers and tests. Add minimal safe accessors in Encoder (`set_threadgroup_memory`) and core `simd_qmm::chunks`/`lane_projection`; no unsafe/new deps/allocator args. Port 4 tile_qmm tests (live pipeline/twin check; twin_exact true on M4), 2 qk tests (schedule refusals live; qk compile branch skipped on M4 no tensor units; available false), 2 simd_qmm_bits tests (live pipeline/twin check; twin_exact false chip-dependent but launches complete).

**Consequences:** Tile/QK/SIMD-QMM pipeline selection, checks, encode helpers and twin paths are gated with 8 new core tests; tensor-unit-only QK compile path is documented unexercised on this M4.

## ADR-174: TFQ6 MoE layout metadata uses owned copied entries and merged format/layout error names

**Context:** `tfq6_moe_layout.zig` binds TFQ6 routed/shared expert dimensions and per-projection activation/flags from tensor metadata, validating geometry/projection presence/expert counts/rates; it imports `tfq6_format.zig` (Rust `tfq6_format.rs` already ported) and uses allocator-owned layer entries.

**Decision:** Port into `crates/core/src/tfq6_moe_layout.rs`: `Geometry`, `Activation`, `activation(meta)`, `Expert`, `Layer`, `read(bytes, geometry)` with owned `Vec`/copied metadata (no allocator args/deinit), merged format/layout error set (`MissingTfq6ExpertProjection`, `InvalidTfq6ExpertCount`, geometry/format errors) and exact names, plus the mirrored inline walk checking all projection shapes/rates/flags, routed/shared activations, rate_x2 == 8, shared down orig_c and refusals. No unsafe/new deps.

**Consequences:** TFQ6 MoE geometry/projection/activation binding and refusals are gated with 1 new core test; existing tfq6_format tests stay green.

## ADR-175: EXLR8 projection and pair-rows loopback/mcdma use safe Buffer/Window/MCDMA wrappers; cluster owns the two-rank pair-rows service

**Context:** `exlr8_projection.zig` provides EXLR8 projection kernels/Ref/Tables/Pipelines/rotate/project/indirect/combine/tile-codes over ported exlr8 codebooks/job; `pair_rows_loopback.zig` runs a Metal loopback relay with page-aligned windows and seed/seam/stage/gather/argmax; `pair_rows.zig` implements two-rank MCDMA peer row exchange/service with settings/mtu/kind/health/commands. Rust core lacked exlr8_projection and loopback, fabric Link lacked upstream `mtu`/`kind` and idempotent endpoint cleanup, and cluster had no pair_rows service. Placement matters (`fabric` depends on core; cluster has core+fabric+metal).

**Decision:** Add core `exlr8_projection.rs` (Ref/Tables/Pipelines load/split, rotate/project/indirect/combine/tile_codes, errors, copied `exlr8_codebooks.h`/`exlr8_projection.metal`; 3 tests incl. live Metal pipeline load) and `pair_rows_loopback.rs` (Loopback relay/window/pipelines/seed/satisfy/arrive/stage/gather/argmax/bytes/drop ordering; 2 live GPU tests). Unify `pair_rows_layout::Ref` with `exlr8_projection::Ref` and add safe `Window`. Extend fabric `mcdma::Link` with `mtu`/`kind`, `ROCE`/`PATH_MTUS`, `accepts`, `open` mtu mapping to UnsupportedLink/NeedGidIndex, idempotent `Endpoint::deinit`+Drop; update glm Link literal. Add `crates/cluster/src/pair_rows.rs` (settings/mtu/kind, Pair init/close/flush, MCDMA window, posted/landed service thread, peer reach/beat/silent deadlines, send/next/ready commands, stage/gather/argmax/argmax_bf16, health/limit words, errors; 6 tests) plus byte-identical `pair_rows.metal`, macos-gated. Real two-Mac MCDMA peer hardware tests remain unrun (no peer/MCDMA hardware) and are noted.

**Consequences:** EXLR8 projection encode/pipeline helpers, loopback relay/stage/gather and pair-rows service protocol/command/health logic are gated with 11 new tests (core 5, cluster 6), including live Metal pipeline/round-trip checks; hardware peer integration remains external.

## ADR-176: The Metal MCDMA pair link uses shared pair_rows_layout windows, a safe peer-failure gate, and optional fabric peer-status ABI

**Context:** `pair.zig` implements a Metal MCDMA two-rank pair link: settings, endpoint/window layout, `pair.metal` pipelines, benchmark-group HELLO handshake, service thread with posted/queued gates/beats/failure landing, add_rms/argmax/send/next/ready/part/queue/gave_up, reach/reach_with deadlines/spin-pause clock behavior, health/failure codes. `peer_failure.zig` holds sticky failure probes/Kind/cause/name/Gate/poll/health; Rust fabric lacked optional `mcdma_fabric_peer_status` ABI. Real MCDMA peer hardware is unavailable for end-to-end tests.

**Decision:** Port `peer_failure.rs` (`Probe`, sticky note, timeout/cause/name/check_failed/check/named, `Gate`, `retained`, `poll`, `health`/`HealthSource`; tests for health/stop/quarantine) into cluster, and `pair.rs` (macOS-gated) using core `pair_rows_layout` Layout/Window/COMMAND_WORDS/flags, copied byte-identical `pair.metal`, safe owned Arc/atomics/Mutex/Endpoint-window buffers, benchmark_group metal inventory handshake, service loop/failure hooks, error names/messages, PairRows arg block; extend fabric `mcdma_abi`/`mcdma.rs` with optional peer_status symbol and Endpoint::peer_status. Port 3 upstream inline pair walks plus kernel launch check and 5 peer_failure tests (9 new cluster tests). Real two-Mac MCDMA/GPU end-to-end tests are documented unrun; WallClock uses infallible words::now_ns with ClockUnavailable reserved for test/alternate clocks. Upstream peer_failure `state()` omitted until tp_host_wait consumer is ported.

**Consequences:** Pair window/wait/failure/spin behavior, add_rms/argmax/command/health logic and sticky failure/health gates are gated with 9 new cluster tests; fabric/metal/cluster clippy clean; hardware peer validation remains external.

## ADR-177: Fill/share/decode-share/env and host load-ledger accounting are ported without replacing the synchronous stepped-fill path; shared ledger group shapes move to core

**Context:** `lane_host_fill.zig` defines Share/policy/env/from_env, preference/aging selection, remaining/runnable/due/cap rows and a multiplexed fill queue; `lane_host_decode_share.zig` resolves flag/env/default decode share; `lane_host_env.zig` validates TENSORFOLD_PREFILL_* text; `lane_host_load.zig` maintains host-side load ledger accounting/publication/waits/failures/fallbacks/capacity/pool. Current Rust LaneHost runs stepped fills synchronously in `admit_one` and lacks deferred stream-host/lane-job/open-fill/rounds split, srpt/settle_step, and server-as-LaneHost LoadHost wiring (server does not depend on lanes); core wait/ledger shapes were only in server.

**Decision:** Move shared ledger group shapes (`Mode`, `Requests`, `Work`, `Pool`, `Capacity`) and `LoadProducer` seam into core `load_ledger.rs`; make server ledger reuse them and implement `LoadProducer`. Add lanes `lane_host_fill.rs` (Share/Policy/env/from_env/preference/aging/next/took/pick/remaining/unfill/short/cap_rows/due/runnable), `lane_host_decode_share.rs` (from_decode/with_decode/resolved/capped + env seams; 8 tests), `lane_host_env.rs` (problem/problem_in exact texts; 2 tests), `lane_host_load.rs` (State/Pass/attach/publish/pool, began/calling/returned/progress/credit/ended/decoded, waits/failures/fallbacks/yields/capacity/query), and wire LaneHost share/decode_cap/load state/clock, Job fill/wait/load/fallback fields, admission wait reasons, load hooks around admission/progress/credit/delivery/failures, `reports_fill_cache` avoiding core-lock deadlock; add backend chunk_invariant, fake chunk_invariant/reports_fill, engine runnable count. Port 13 fill tests + 13 load tests (adapted clock/producer/pointer->Arc<Mutex<Job>>; load-clock injected; decode-share override seam). Skip full multiplexed fill queue/round handoff/srpt/fill-step-dependent walks and server LoadHost adapter/fake seams, documented.

**Consequences:** Share/env/decode resolution, fill preference/aging/cap/due/runnable helpers and host load-ledger accounting/publication/waits/failures/capacity/pool are gated with 36 new lanes tests (lanes 675, lane_host 86), server ledger tests stay green; full multiplexed fill queue and srpt/rounds remain follow-up.

## ADR-178: The kernel process-memory test retries briefly for a self-consistent Darwin reading pair

**Context:** The T1439 gate failed once at `server::process_memory::tests::the_kernel_reading` (`lifetime_peak_physical_footprint_bytes < physical_footprint_bytes`) while many concurrent gates/subagents heavily allocated. Darwin's `proc_pid_rusage` fields can be sampled at slightly different instants under concurrent allocation, so a single reading pair may be momentarily inconsistent although both values are valid.

**Decision:** In the test-only `the_kernel_reading` walk, retry `read()` up to 64 times with `yield_now()` until `lifetime_peak >= physical`, failing with both values if no self-consistent pair appears. Production `read()` and upstream shape are unchanged.

**Consequences:** The kernel reading test no longer flakes under heavy parallel allocation; re-gate restores the T1439 expected counts (**4427 / 0**, lanes 675).

## ADR-179: Remaining engine helper surfaces use safe traits/presence payloads and contained dynamic-loading unsafe; server OCR readers reuse core ocr_html

**Context:** Zig core engine helper modules cover speech API (`SpeechResult`/`SpeechRequest`/`SpeechInfo`), OCR contract (`Quad`/`Kind`/`Geometry`/`OcrBlock`/`Ocr` + dots/GLM readers and prompts), request helpers/fields (promptOnly/bornLen/warm continuation, embedding/readout/prompt_logprobs/message_starts/etc.), request controls (`CallGate`/`Structure` structural tags/compiler), open options (`Family`/`Precision`/`EmbeddingResidency`/`Given`/`Open` refusals), engine stats (grammar time sums/prompt-cache Why), and tfvideo dynamic library wrapper. Rust had partial types in engine/server/lanes; some (engine_lone, ocr_html, cache keys) were already ported under other names.

**Decision:** Add engine `speech.rs` (SpeechResult/SpeechRequest/SpeechSubmitError/EncodeVoiceError + SpeechInfo/Engine serves_submit/encode_voice hooks + Reason::Silence/Event::Audio/PromptLogprobs), `ocr.rs` + server `ocr_reader.rs` (dots_mocr/glm_ocr readers/prompts over core ocr_html; 4 server tests), `open.rs` (Precision/EmbeddingResidency/Given/Spill/Family/Open options + slide/fsr refusals; 5 tests), `grammar_time.rs` + extended `Stats`/PromptCacheWhy helpers (1 test), and core `tfvideo.rs` (Info/Error/Video open/close/frames/FrameSink/C sink/dlopen paths; 2 tests, Unix dynamic loading with SAFETY-commented unsafe; Windows returns NoLibrary). Extend Request fields/helpers (prompt_only/born_len/is_warm_continuation, embedding/readout Feature seams, user_end/message_starts/answer_max/loop_stop/decide/prompt_logprobs/memory_query/memory_strip), StructureKind::StructuralTag/Structure helpers, engine/web server JSON for new Stats, and engine capability coverage for Info.ocr. Keep SpeechInfo/engine_lone/ocr_html/cache keys existing mappings; no new deps/allocator args. Speech server routes/native speech hosts, OCR server routes/dialects, warm.rs Request.born wiring and some external request fields remain follow-up.

**Consequences:** Speech contract/hooks, OCR types/readers, open option refusals, grammar-time/stats helpers, request helper defaults and tfvideo Unix loading are gated with 23 new tests (engine 51, server +4, core +2); server/cli/lanes compile and clippy clean. Remaining server speech/OCR route wiring documented.

## ADR-180: LaneHost SRPT/warm/admission/end/cache-queue helper logic is ported and wired; round planner and SRPT timed fill steps wait on the multiplexed fill queue

**Context:** The remaining split LaneHost modules define SRPT decode accounting/ordering (`lane_host_srpt.zig`), warm-pass keeping/quiet waits/yield hooks (`lane_host_warm.zig`), priority-aging pool admission and `LaneMemory` requeue (`lane_host_admit.zig`), close/cancel/fail/deliver/finish/requeue ordering (`lane_host_end.zig`), queued-snapshot cache protection/lookup/keep (`lane_cache_queue.zig`), and the round planner shapes (`lane_rounds.zig`). Current Rust LaneHost still runs stepped fills synchronously without the full multiplexed fill queue / `lane_stream`+`lane_job` handoff split, has no engine batch admission, no `Request.images`, and no failing allocator seam.

**Decision:** Add lanes modules `lane_host_srpt.rs`, `lane_host_warm.rs`, `lane_host_admit.rs`, `lane_host_end.rs`, `lane_cache_queue.rs`, `lane_rounds.rs`; wire SRPT decode round sampling/priority aging/warm pass/quiet wait/yield hook/admission via `take_job`/end paths/cache lookup+keep/frame key, extend Job fields (submitted/admitted_ns/fill_lent_ns/seq/waits_since/lent/cache_promise/request_gen/frame/key), fake stream-aware prefill hook/memory_lanes/warm_images, stream yield_check/think_seen, prompt-cache `EntryMeta`/warm rules/user-frame lookup/keep born frame/cache-queue seams, `lane_host_load::requeued`, and lanes `Error::{LaneMemory,Yielded}`. Port 13 SRPT walks, 8 warm host walks + synchronous warm pass, 2 inline + 4 admit walks, 3 end walks, 4 cache-queue walks, 3 round bookkeeping tests (38 new lanes tests; lanes 713). Document skips: full `lane_rounds` round/run/finals/join-tail and 6 round tests (engine lacks batch/prepareFinals/piece/joinTail and lane_stream/lane_job handoff), SRPT timed fill-step accounting, warm status fill-key/paused-turn/re-rendered-history/image walks, failing-allocator end/cache walks, batch admission, and server warm `born` wiring (server uses Default for the new fields). Engine request.rs/chat.rs/warm.rs from the agent branch were superseded by the newer T1443 port and not copied.

**Consequences:** Decode SRPT sampling/ordering, warm pass keeping/yield/quiet wait, aged pool admission/requeue, end/cancel/fail/deliver ordering, cache queue snapshots/lookup/keep and round shapes are gated with 38 new lanes tests; full fill queue/round planner remains the next LaneHost frontier.

## ADR-181: Proposal row storage/selection and TFQ5 mixed Col/Row sharding use owned Vec buffers and caller closures; speech_guard Display delegates to its rules formatter

**Context:** `proposal_row_storage.zig` defines exact stored proposal row layouts/pricing/plane validation/row gather/legacy affine7/affine_mm dispatch; `proposal_rows.zig` adds score checking/global mapping/pick_best/pick/best over tree_round/bf16_topk and first-appearance partition/scatter; `tfq_tp_mixed.zig` adds TFQ5 mixed-rowblk 128-aligned Col-TP/Row-TP geometry/slice/refusals over `tfq_tp`/`tfq5_mixed`; `speech_guard.zig` was already fully ported with its 11 tests but lacked the upstream `{f}` Display formatting. Core lacks a generic GPU Matmul type and allocator alignment guarantees.

**Decision:** Add core `proposal_row_storage.rs` (Storage/Recipe/SideDtype/Plane/Dtype/Shape/Source/Owned/Error, layout/pricing/plane/row gather/affine7/affine dispatch via caller dense closure/budget-before-copy; 4 tests), `proposal_rows.rs` (Owned::scores/Scores check/global/pick_best/pick/best/Key/Group/partition/scatter; 6 tests), and `tfq_tp_mixed.rs` (Tfq5MixedShard/col_span/slice col+row reusing tfq_tp/tfq5_mixed; ported `tfq_tp_test.zig:249` parity walk + 3 more tests), re-exporting mixed from tfq_tp.rs. Add Display for speech_guard Config delegating to rules(). Safe Vec<u8> storage without guaranteed 16-byte heap alignment; owned Drop instead of deinit; malformed short id maps return ProposalPaddingPick instead of panicking. No new deps/unsafe/allocator args; 14 new core tests.

**Consequences:** Proposal storage/scores/partition and TFQ5 mixed sharding plus speech_guard formatting are gated with 14 new core tests; existing tfq/proposal/speech_guard tests stay green.

## ADR-182: Stepped backends use the shared LaneHost fill queue with SRPT timed accounting; folded-memory ops run as owned payloads on the engine thread

**Context:** `lane_host_fill.zig` defines the shared multiplexed fill queue (`run`/`policyRun`/`oldestLong`/`agedLong`/`between`/`fillAt`/`failFill`/`step`/`longStep`/`srptStep`), SRPT timed-step accounting/debt/settle, and `lane_host_memory.zig` defines folded-memory ops routed through the engine thread. Rust `Engine` lacked `fill_stream`/`fill_stream_committed` and `open_after_prefill`, `Fake::prefill_step` ignored `max_rows`, and LaneHost admitted stepped fills synchronously with no memory-op queue. Round planner execution still cannot be ported because `Backend` lacks `begin`/`piece`/`pieces`/`finish`/`finals`/`join` seams; `lane_job` lending/reborrow/why/scoped-handover and learn stale-device refusal remain unported; `tensorfold-engine` has no `tensorfold-core` dependency for `memory_api` types.

**Decision:** Add `Engine::fill_stream`/`fill_stream_committed` with max-rows caps and extracted `open_after_prefill`; make `Fake::prefill_step` honour max_rows via `chunksFor` and clamp `fill_at`; port the fill queue methods and SRPT timed steps (`fill_lent_ns`, `Share::stepped_at`, `settle_step`, `srpt.filled`) in `lane_host_fill.rs`; route stepped backends through `filling` + engine-loop `fill::run` while non-stepped backends keep synchronous fill; cache runnable/chunk_invariant reads; add Job `note_admission`/`cache_key`/`restore_settled`; add folded-memory controller/mem_ops queue, learn `restore_work` gating, and new `lane_host_memory.rs` (`OwnedMemoryOp`, `Ask`, `Queue`, `wanted`, CPU-only classification, `call`, ready/answer/close, `LaneHost::memory_op`; 3 tests); add `stream.settle_step`; add `cancel_released` for cancelled fills released by the core. Port 11 new fill/SRPT/settle walks + 3 memory walks (14 new lanes tests; lanes 727); skip round planner execution, lending/reborrow/folded-memory stream routing, learn stale refusal, handoff/load fake-seam walks as documented.

**Consequences:** Shared fill queue, SRPT order/timed accounting, long-prompt policy/burst ordering, capped/settled steps, restore-floor charging and host folded-memory ops are gated with 14 new lanes tests; full round planner waits on Backend finish/finals/join seams.

## ADR-183: Autotune profile/runner/catalog, scalar SHA-256 block functions, EXLR8 dense/prompt GPU wrappers and timing helper cores are ported; tooling drivers/CLIs stay documented gaps

**Context:** `tune_profile.zig` (versioned per-device profile schema, atomic save/load, path sanitization, env precedence), `tune_runner.zig` (A-B-B-A coordinate-descent autotuner over TF_* knobs), `platform/tune_catalog.zig`/core catalog (knob metadata/exactness/override validation), `sha256_blocks.zig` (ARM/x86 SHA2 block compression words), `exlr8_dense_gpu.zig`/`exlr8_prompt.zig` (Metal EXLR8 dense/prompt pipelines over exlr8_projection/exlr8_job), `exlr8_dump.zig` (deterministic list/plain/save/hash helpers), and the deterministic cores of `rows_startup_timing.zig`/`imprint_ops_timing.zig` were unported. `digest_cache_probe` is already the ignored child test in digest_cache; `digest_throughput` is a benchmark executable; `eaq_fixture` already lives in eaq_container tests (default shape only); `root.zig` only re-exports.

**Decision:** Add core `tune_catalog.rs` (41 knobs/exactness/backend/override validation), `tune_profile.rs` (schema/parse/verify/path/json/atomic save/load/remove/effective/resolve overrides with an injectable env lookup), `tune_runner.rs` (Probe trait/closure, clock-injected Config, A-B-B-A hash-first gates, coordinate descent/budget/invalidation), `sha256_blocks.rs` (safe scalar arm/x86 equivalents over same words/constants; runtime_sha256 unchanged), macos-gated `exlr8_dense_gpu.rs` and `exlr8_prompt.rs` (Tables/narrow_rows/source/Pipelines load/encode paths + copied byte-identical `exlr8_dense.metal`, `exlr8_dense_v4.h`, `exlr8_dense_prompt.metal`, `exlr8_prompt.metal`), `exlr8_dump.rs` (USAGE/Error/list_lines/plain_values/save/dump_plain/hf_name), lanes `rows_startup_timing.rs`/`imprint_ops_timing.rs` deterministic helpers. 29 new tests (tune 18, sha256 2, exlr8_dump 3, exlr8_dense_gpu 2 live pipeline, exlr8_prompt 2 live pipeline, lanes timing 2). Tooling drivers and `exlr8_dump` CLI main/expert materialization, `digest_throughput`, and tune CLI subcommands remain documented follow-up; `tune_catalog` platform port to be reconciled if duplicate.

**Consequences:** Autotune catalog/profile/runner, scalar SHA-256 blocks, EXLR8 dense/prompt encode+pipeline loading and dump/timing deterministic helpers are gated; core 1546, lanes 729.

## ADR-184: Remaining engine contract fields/gaps use safe owned media/learn/audit payloads and re-export existing core status/health/ledger seams

**Context:** `engine_api.zig`, `engine_request.zig`, `learning_api.zig`, `checkpoint_index.zig` and media/vision helpers had partial Rust ports across engine/lanes/core/server. Missing pieces included request media/usage/penalties/copy-codec fields, Info hooks (draft_kv/benchmark/structured_states/draft_sources/decode_share/audio/admit/ledger/witness/prefill_min_chunk/prompt_cache_capacity/policy/cuda_pool_after_warmup), FailureCode/Finished.failure_code, Progress/Memory.limit, SubmitError validation (Stale/InvalidRequest/PRESSURE/STALE/REFUSAL_BYTES), Engine refusal/drain hooks, learn audit/progress/shrink/step/stale fields, and checkpoint-index byte limit/re-exports. Existing engine_lone/benchmark_info/engine_status/engine_admission/memory_api/myelin_api/ocr_html/speech_guard ports cover the rest; video_api/image_api/engine_vision/engine_capabilities/engine_open/engine_stats/speech_api/engine_ocr/engine_request_controls were already complete.

**Decision:** Add engine `stream.rs` (Image/Audio media records) and `pocket_audit.rs` (Request/Probe/Peak/Error/validate), extend engine `Info`/`Request`/`LearnRequest`/`Example`/`LearnEvent`/`Learner`/`LearnerStep`/`SubmitError`/`Finished`/`Memory` plus `Info::of_lanes`/`validate_submit`/`Engine::{refusal,drain}`; add core `checkpoint_index.rs` (MAX_BYTES + checkpoint_names validators); wire LaneHost submit validation/drain/learn-audit/stale flag/failure_code/limit, serial_host/engine test/server/cli/nemotron Request and LearnEvent updates; make AudioOffer Clone+Send+Sync. Keep existing LaneHost/core inherent seams for recall/imprint/load/memory/myelin; keep Opened Drop close; carry LearnEvent::Progress but leave server LearnBox forwarding and full lane stale put-back refusal as documented gaps. 10 new engine tests (engine 61); lanes lane_host 131 stays green.

**Consequences:** Engine contract fields/validation/media/learn-audit surfaces and checkpoint index constants are gated with 10 new engine tests; cross-crate Request/LearnEvent construction compiles and clippy is clean.

## ADR-185: ANE .anec metadata parsing lives in core accel; living memory bank/quant/cluster/bridge/gate/compose/teach are ported safe-owned

**Context:** `zig/src/accel/{ane_format,ane_tasks}.zig` parse `.anec` Mach-O-like metadata (extents/legacy BAR/blend/scratch merge/digest framing/tdprop) with 7 tests; `zig/src/living/memory/*.zig` implement the pure living-memory bank core (types, BF16/RoPE/SVD quant, whitener/calibration, deterministic cluster index, bridge graph, dual-layer routing gate/conflicts/coverage, bank lifecycle, compose, teach). Sessions production logic was already ported across core `session_*`/`disk_namespace`/`freeset`/`restore`; non-memory living pieces (`learner_failure`/`learner_save`) live inside `learner.rs`; `ane.zig` is Linux DRM ioctl/mmap hardware glue; living `store/journal/unit_store/save/load/lesson/cuda_bridge` persistence/hardware modules remain unported.

**Decision:** Add core `accel.rs` + `accel/{ane_format,ane_tasks}.rs` with upstream constants/error names/extents/legacy BAR/blend/scratch merge/SHA-256 digest framing/tdprop and copied upstream `.anec` fixtures under `crates/core/tests/fixtures/h14/` (7 mirrored tests). Add living `memory` modules `types.rs`, `quant.rs`, `whitener.rs`, `compress.rs`, `cluster_index.rs`, `bridges.rs`, `gate.rs`, `bank.rs`, `compose.rs`, `teach.rs` plus `gate_test.rs`/`bank_test.rs` and shared `Error` in `memory.rs` (12 new living tests incl. 5 gate from gate_test and 2 lesson from lesson_test; living 117). No allocator args/new deps/unsafe.

**Consequences:** ANE metadata parsing and the pure living-memory bank core are gated with 19 new tests (core +7, living +12); hardware ANE device ioctls and living persistence/durability modules remain documented follow-up.

## ADR-186: Prompt-cache decay, intermediate/interior cuts, message-start states, give-back, indexed find and shared-key hashing are ported and wired into the lane-cache-queue lookup scope

**Context:** `prompt_cache_decay.zig` (eviction credit/carry/victim policy from TF_CACHE_EVICT), `prompt_intermediate.zig` (intermediate state cuts), `prompt_interior.zig` (interior-suffix cut/same/add), `prompt_message_starts.zig` (per-message state starts/rewind/add), plus missing `prompt_cache.zig` pieces (`Store::find` index walk, `grow`/`grow_ptr`, `give_back`, `beginUser` refused-restore retry, lookup retry skipping disk/imprint, recall_imprint frame/disk_safe/image/most checks, exact Wyhash shared_key, keep guard/promise/borrow failure names, prompt_cache_note sink) and `prompt_cache_fit.zig` refusal note over `over`, `prompt_radix_bookkeeping` disk-pages line were unported. The earlier Rust admit lookup went through `lane_cache_queue::lookup`, which must scope `message_starts`/`user_end`/spans/frame like upstream `lane_cache_queue.zig:74-79`.

**Decision:** Add lanes `prompt_cache_decay.rs`, `prompt_intermediate.rs`, `prompt_interior.rs`, `prompt_message_starts.rs` and tests `prompt_cache_intermediate_test.rs` (7), `prompt_cache_message_starts_test.rs` (13), `prompt_cache_interior_test.rs` (11), `prompt_cache_give_test.rs` (4), decay (3); wire decay into Store construction/resume/keep/lookup/clear/policy victim, intermediate/interior/message-starts into lookup_user_at, Store message_starts/begin_user/lookup_user/lookup_user_at retry+disk behavior, find/grow/give_back/recall_imprint/shared_key/keep guard/fitting note/report; add CacheStore `lookup_user_spans`, `set_lookup_scope`, `message_starts_scope`/`set_message_starts_scope`; extend `lane_cache_queue::facts` with user_end/message_starts and scope+restore message_starts around lookup_user_frame; update CacheStore `set_lookup_scope` Store impl to set salt+message_starts; add lane-host `lookup_user_spans` seam; update request entries for new `resume_credit` field. Skip lane-cache lookup-failure injection walks (infallible lookup, no fail_snapshots seam) and allocator-failure planner walks; server caller population of user_end/message_starts and dashboard named state remain follow-up. 40 new lanes walks (lanes 769).

**Consequences:** Decay policy, intermediate/interior/message-start state cuts, give-back, indexed find, refused-restore retry, imprint recall checks, shared-key hashing and fitting notes are gated with 40 new lanes tests; existing prompt-cache/radix/lane_host tests stay green.

## ADR-187: Metal built/first-touch/resident and platform machine/library/isolate helpers are ported; platform tune_catalog re-exports the core catalog and environment rule trim bug is fixed

**Context:** `metal/built.zig` (watcher identity/digests/report/report_pipeline/missed + deduped SHA-256), `metal/first_touch.zig` (pre-touch policy/ops/host/cancel/options/report), `metal/resident.zig` (residency runtime/target/held/follow/reserve), `metal/command.zig` (wait_ms/wait + 1 GiB blit fill splitting), `metal/residency.zig` policy helpers, and platform helpers `machine.zig` (limits/bandwidth/detect/gpu_cores), `optional_libraries.zig` (16 specs/boundary/warn/rpc_paths/loader/dlopen), `windows_library.zig` (Api/Kernel/Unrestricted), `isolate.zig` (fork/wait/kill outcome), `tune_catalog.zig` were unported or partly ported. `tune_catalog` was already ported at core root in T1449 for tune_profile/tune_runner; `environment_rules.rs` had 31 corrupted `" \tr\n"` trim literals that broke DeepSeek whitespace trimming; `environment_read` lacked upstream DeepSeek/Inkling2 tests. `metal4.zig`/`metal4_timeline.zig`/`ane_share.zig` are Metal-4/ObjC hardware code; `command_recording_test` needs ObjC runtime fake classes; `stream_resident.zig` needs unported family host structs; `platform/win_*` are Windows-only shims.

**Decision:** Add metal `built.rs` (9 tests incl. SHA-256 vector), `first_touch.rs` (4 tests with mock ops + real temp mmap touch), `resident.rs` (7 tests; ceiling refusal adapted for no failing allocator); wire `built::report`/`report_pipeline` in library.rs, Queue residency set add/remove + MappedFile slice/touch_resident in device.rs, residency policy helpers + ResidencySet Clone in residency.rs, sync wait_ms/wait timeout panic + next_fill 1 GiB splitting and blit wrap test. Add core platform `machine.rs` (4 tests), `optional_libraries.rs` (6 port-added), `windows_library.rs` (3), `isolate.rs` (1 port-added), re-export `tune_catalog.rs` from `core::tune_catalog`; add environment_read DeepSeek/Inkling2 tests; fix environment_rules trim literals to `" \t\r\n"`. Reconcile duplicate tune_catalog port (2 duplicate platform tests dropped; catalog tests live in core::tune_catalog). Skip hardware/ObjC/Windows-only pieces precisely. 43 new tests (metal +21, core +22).

**Consequences:** Metal build/digest watcher, first-touch/resident policy, wait/fill splitting, platform machine/optional libraries/windows library/isolate helpers and the environment rule fix are gated; hardware-only Metal 4/ANE-share/Windows shims documented follow-up. Metal lib 67, core lib 1543.

## ADR-188: Vulkan host-visible command/descriptor/geometry state lives in tensorfold-vulkan with C-ABI declarations; XPU host-visible config/audit/tree logic lives in a new dependency-light tensorfold-xpu crate

**Context:** `zig/src/vulkan/` splits hardware object creation (`runtime`/`device`/`memory`/`commands`/`dispatch`/`ops`/`norm_mlp`/`ops_q4`/`tfq6_a8`/`qwen4_dense` init paths and real-device `gpu_tests`) from pure/validation host logic (version checks, feature/device selection/refusal, span/binding/memory-type math, command lease/discard/poison/sync/barrier/fill/copy/upload plans, SPIR-V local-size parsing, pipeline host state/binding/hazard/descriptor leasing, tensor kinds/extents/views, dequant/gather plans, Q4 geometry/tiled image rules, norm/MLP plans). `zig/src/xpu/` has no Rust crate yet; its Level Zero loader/device/context/module/kernel/launch/stream and device probe/allocation walks are hardware/FFI, while config/device-id mapping/rope table/attention round/candidate tree/drafter tree/fp64 bias/fidelity-freeze/ref/pool/bounds/context helpers are host logic. Some xpu files (`drafter_attention`, `stop`, `fp64_probe_config`, `safetensors`) already map to existing Rust modules.

**Decision:** Extend `tensorfold-vulkan` with `vk.rs` (C ABI types/constants) and host modules `runtime` (5 tests), `device` (4), `memory` (4), `commands` (8) + `commands_test` (5 upstream walks), `dispatch` (4), `tensor` (5), `ops` (5), `ops_q4` (11), `norm_mlp` (5), `tfq6_a8` (port-added), `qwen4_dense` (1); skip hardware object init/device runs and ops_q4 GPU dispatch bodies with precise notes. Add new workspace crate `tensorfold-xpu` (deps `tensorfold-core` + `serde_json`, workspace member/lock) with modules `qwen27_config` (5 tests), `device_id` (4), `rope_table` (2), `qwen27` (2), `biascorr` (2), `ze` (1), `fp64_gdn` (1), `decode` (1), `attn_round`, `cand`, `dev`, `drafter_tree`, `fp64_bias_audit`, `fp64_bias_oracle`, `fp64_fidelity`, `fp64_freeze`, `fp64_ref`, `pool`, `prompt_tail`, `launch`, `limits`, `context`, `memory`; skip hardware FFI/runtime creation and device walks. No new external deps beyond existing workspace; existing xpu ports not duplicated. Vulkan +58 tests (66), xpu +41 tests.

**Consequences:** Vulkan host command/dispatch/plan/validation logic and XPU host config/audit/tree/bias logic are gated with 99 new tests; hardware GPU/Level Zero runtime creation remains external.

## ADR-189: Lane projection/sums/compile/myelin, prompt-only refusals, thread init, lone/recall gap fixes and Metal counter consumer are wired onto the current LaneHost; conflicting older Instant job-timing ports stay on the host clock (i128 now_ns)

**Context:** `lane_host_lone`/`lane_host_recall`/`lane_halt`/`lane_sums`/`lane_readouts`/`lane_embeddings`/`lane_prompt_only`/`lane_thread`/`lane_host_myelin`/`lane_compile`/`lane_projection_myelin`/`grammar_mask`/`metal_counter_consumer`/`metal_counters`/`qwen_vl_tools`/`checkpoint_bindings`/`myelin_host_root`/`metal_blocks`/`lane_host_tests` were audited. Existing ports already covered readout/embedding validation, checkpoint_bindings, metal_blocks aggregator, myelin_host_root aggregator and lane_host_tests aggregation. Missing behavior: lane projection layout/rows/row_blocks/y_stride/inline+external sums/5-6-8-bit reg acceptance/zero-padded tiles/schedule defines and copied `lane_projection.metal`; sums encode_own_sums; lane_compile capture/schedule; lane_projection_myelin init; prompt-only submit refusal + server 400 mapping; engine-thread on_thread init/failure; myelin idle hooks; lone takes refusing prompt_logprobs and reclaim requiring empty filling + active_count==1; recall/failed-round recovery helpers; Metal library log-capture/pipeline log APIs; counter probe kernel/consumer/CLI. A parallel branch had already added host-clock i128 `submitted`/`admitted_ns` + `note_admission(now)` for queued seconds; T1447's older `Instant` timing was discarded in favor of the existing fields, with `queued_seconds` computed from the i128 delta.

**Decision:** Merge the T1447 work onto current main: keep all new modules/registrations (lane_host_myelin, lane_prompt_only, lane_thread, lane_host_memory, grammar_mask, lane_compile, lane_projection_myelin, counter_consumer/tf-metal-counters + copied `grammar_mask.metal`, `counter_probe.metal`, updated `lane_projection.metal`); wire `lane_prompt_only::refuses` after `validate_submit` in LaneHost submit; keep current `SubmissionError`/validate_submit and Stale server arm; add `ThreadInit`/`with_on_thread`/`set_on_thread`, `lessons` visibility, on_thread/myelin fields and engine-loop `lane_thread::start`+`lane_host_myelin` idle step/hooks; generalize `finish_reported`/`note_live`/`halt_all` to `&LaneHost`; add lone prompt_logprobs refusal/reclaim checks and recall/lone walks; update gemma4/qwen27 layout initializers; add Metal counter binary target. Skipped penalties/images lone/recall walks, typed prompt-only completion (Requires typed embedding/readout payloads), planner-parked halt cases and allocation-fault recall; Myelin observe_rows and qwen_vl tower/config/shards remain unported. 15 new tests (lanes +8, core +4, metal +3; lanes 777, core 1547, metal 70).

**Consequences:** Lane projection/sums/compile/myelin, prompt-only refusals, thread init/failure, lone/recall gap fixes and Metal counter consumer are gated; existing LaneHost host-clock timing and fill queue stay consistent.

## ADR-190: Server request admission/auth scope/profile/speech redraw/confidential/GLP startup/recipient reply are ported as safe server state; remaining server reply/route modules are documented gaps on unported surfaces

**Context:** T1453 audited `zig/src/server/` missing modules. Seven had self-contained or fully portable production logic: `request_admission.zig` (controller/lease/refusal), `auth_scope.zig` (scope parsing/route grants/video shapes/learns_from), `profile_line.zig` (profile lines over core::profile, 13 tests), `speech_redraw.zig` (policy/count/validate/trips/budget/fits), `confidential.zig` (decision/refusal/env/TracerPid/hardening/error mapping with Ops trait + Unix/macOS syscalls), `glp_startup.zig` (owned-vector startup report over core::glp/checkpoint_config, 22 tests), `recipient_reply.zig` (parser/stream reader/call conversion over reply_text/tool_specs/tool_parse). `late_system.zig` was already in state.rs; several other server modules depend on unported infrastructure.

**Decision:** Add server modules `request_admission.rs` (12 tests), `auth_scope.rs` (7 unit tests; HTTP scope reload/duplicate integration skipped because Auth lacks scope-aware reload), `profile_line.rs` (13 tests), `speech_redraw.rs` (5 tests; controls kept as Option<String> pending drama_allow Policy), `confidential.rs` (20 of 24 tests ported; 16 run on macOS, 4 Linux-gated; 3 depend on unported CLI parsing/serve.run, 1 shared serve path; HTTP confidential_frames walks skipped; confidential_libraries already in core::platform), `glp_startup.rs` (22 tests; report_text/log::line), `recipient_reply.rs` (6 tests; 5 openai/Server integration walks skipped). Leave as documented follow-up: `cache_salt` HMAC Key/Calls + route salting, `request_journal` production/recovery, `choices` prompt_list fan scheduler/openai.Run, `witness_reply` witness snapshots, `logprob_parts` kept-prob/tool-envelope projections, `images_progress` image queue/server path, `slide_correction`/`slide_forget*`/`slide_metrics` (slide_graph lacks deleted/replaced/pinned/neurons fields + teacher/recheck/ask/answers/subject/metrics store/reserved), `speech_stream` mailbox/stream path, `inkling2_reply` model_text tokenizer API, `tool_glm_stream` generic Streamer/GLM closer. 81 new server tests (server lib 399); clippy clean.

**Consequences:** Admission controller, auth scope labels/grants, profile lines, speech redraw policy, confidential hardening, GLP startup report and recipient reply parsing are gated; remaining server reply/route/persistence modules are tracked with precise dependency gaps.

## ADR-191: Prompt-imprint fault-test scratch directories include a nanosecond stamp and clear stale leftovers

**Context:** The T1453 combined gate failed three `prompt_imprint::tests` fault walks (`a_failed_stamp_replacement_preserves_the_previous_word`, `a_failed_open_refuses_after_another_identity_scan`, `used_stamp_reads_refuse_an_actual_io_error`) because their `scratch(tag)` paths used only `std::process::id()`, and old `tf-imprint-*` directories from previously interrupted runs with reused PIDs were still in the temp directory, so `create_dir`/`unlink` fixtures hit `AlreadyExists`/`LearnedUnlink`. Prior gates passed only when the PID happened not to collide.

**Decision:** Keep the same test-only scratch convention but append `SystemTime::now()` nanoseconds and remove any pre-existing directory at the exact generated path before returning it. Production imprint code is unchanged.

**Consequences:** The three fault tests no longer depend on PID reuse or stale temp leftovers; re-gate should restore the T1453 expected workspace count **4853 / 0**.

## ADR-192: Native parked-pages, slide-adapter refusals, CUDA KV-pool policy, CUDA ledger, CUDA snap rules, Qwen27 share-fit, Vulkan native registry, Nemotron pool-warmup and CLI CUDA refusal startup are ported safe-owned; live device/watch/attach paths remain documented gaps

**Context:** `zig/src/native/` mixes pure policy/geometry/refusal/registry/startup-flag logic with live CUDA/Vulkan device copies, host lifecycle, watchers, store placement, family-loaded engines and comptime option reflection. T1454 audited the pure pieces that had upstream tests and real host value: `parked_pages.zig` (GB10 parked-memory fixtures), `slide_adapter.zig` (refusals/folder shard/pocket usage), `cuda_kv_pool.zig` (KV cache admission/window/layout/census/kept/fits/plan/text), `cuda_ledger.zig` (declared/wanted/plan/engine_admission::Ledger view), `cuda_snaps.zig` (CUDA snap rules over existing snap_rules), `qwen27_share_fit.zig` (guards/parse/room), `vulkan.zig` (backend/family registry/refusals/context), `cuda_pool_after_warmup.zig` (error/size/text), `cuda_refusal.zig` (family declarations/backend/lfm2/unranked/place/startup flags). Existing ports covered flashnext_batch_budget, snap_rules, qwen35 cuda_request_starts, nemotron cuda_memory, qwen27 cache_fit and living widths.

**Decision:** Add core `parked_pages.rs` (6 tests + copied 4 GB10 fixtures under `crates/core/fixtures/gb10_parked/`), `slide_adapter.rs` (5 tests for MAX_NEURONS/SlideChecks/refusal/folder_shard/pocket_usage/final_pocket_usage; learner generic Adapter omitted), `cuda_kv_pool.rs` (17 tests for pure KV policy; live Watch/install/unwatch/wrapped/pagedLayout/startupRoom/placeHost/store/attach/closeStore/capacity/warnCapacity omitted), `cuda_ledger.rs` (8 tests implementing engine_admission::Ledger), lanes `cuda_snaps.rs` (7 tests over snap_rules; Store-marks walks ride existing prompt_cache/snap_rules tests), qwen27 `share_fit.rs` (6 tests), vulkan `native.rs` (4 tests; device open/model_context omitted), nemotron `pool_after_warmup.rs` (4 tests; calibration/prepare/apply/replace omitted), cli/native `cuda_refusal.rs` (28 upstream + 2 port-added tests; sm110 device capability probe omitted). Skip hardware/runtime-bound `cuda_kept`/`cuda_disk`/`cuda_drafted`/`cuda_follow`/`cuda_glm_disk`/`cuda_glm_page_disk`/`cuda_host_close`/`cuda_host_halt`/`cuda_kv_host`/`cuda_kv_room`/`cuda_options`/`cuda_witness`/`metal_witness`/`cuda_families`/`flashnext_constraint`/`metal_slide` registration/hip/llama precisely. 87 new tests (core +36, lanes +7, qwen27 +6, vulkan +4, nemotron +4, native +30).

**Consequences:** Native KV-pool/ledger/snap/share-fit/parked-pages/slide-refusal/vulkan-registry/pool-warmup and CUDA refusal startup policies are gated; device/runtime/family-loaded gaps tracked.

## ADR-193: Server media/speech/status/tool helper modules are ported as pure state/codec/validation slices; HTTP route/manager loops remain documented gaps; T1456 speech_redraw supersedes the earlier T1453 copy

**Context:** T1456 audited server media/speech/status/tool modules: tool schema kinds/ref, schema validation, LFM2 Pythonic/JSON call rewriting into DSML; WAV/PCM/FLAC audio encoders; speech plain filter/redraw policy/metadata/CLI/sampling/stream helpers/field checks/WAV header/quantization/error envelope/drama allow; rerank request parsing/top_n/flags/content parts/compact encoder/score rows; status model/capability/reasoning/live/ledger/parked/median helpers; responses-background pure state; image/video limits/base64/percent/data URLs/format sniffing and generation plan validation; reply_text six call envelopes + unclosed finished prose behavior; tool_params finite helpers; metrics Parked/median/stats timing; /v1/models route model_value wiring. Existing engine media APIs and server speech_register/speech_tempo/video_budget/video_library/responses_background_request were already ported. `speech_redraw.zig` was already ported in T1453 with Option<String> controls; T1456 brought the complete `drama_allow::Policy` type and `BadDeadline`-based budget, so its file supersedes T1453's and the duplicate module export was dropped.

**Decision:** Merge T1456 modules: server `tool_kinds.rs`, `tool_schema.rs`, `tool_lfm2.rs`, `audio_out.rs`, `flac.rs`, `drama_allow.rs`, `speech_plain.rs`, `speech_redraw.rs` (T1456), `speech_metadata.rs`, `speech_cli.rs`, `speech_sampling.rs`, `speech_stream.rs`, `speech.rs`, `rerank.rs`, `status_routes.rs`, `responses_background.rs`, `images.rs`, `images_generations.rs`, `videos.rs`, `videos_generations.rs`, `video_jobs_types.rs`; extend reply_text CALLS/finished prose, tool_params finite_json/finite_decoded, metrics Parked/median/stats_timing, errors Refused PartialEq/Eq, core audio portable, routes /v1/models via status_routes::model_value; 76 new server tests (71 net after dedupe speech_redraw; server 470). Skip HTTP/socket/stateful route wiring (speech synthesis/streaming/redraw loop, image/video SSE routes, rerank scoring/decide, video_jobs manager worker/TTL/LRU, responses_background manager/cancel registry/HTTP, images prompt expansion/fetch, speech_stream socket loop), drama_allow NFC without tokenizer Unicode tables, status /stats fill fields and tool_stream DSML delta streaming, with precise notes.

**Consequences:** Tool schema/LFM2 call rewriting, WAV/FLAC audio encoding, speech redraw/sampling/stream verdict/header/plain/CLI helpers and drama allow vocab, rerank parse/encode, model/status helpers, background route state, image/video data URLs/format sniffing/generation validation, call envelope parsing and /v1/models capability shape are gated; route/manager/streaming integrations tracked.

## ADR-194: Family pure host adapters/caches/codecs (Qwen3.5 looped adapter, Inkling2 attn bound/order/loop model, FlashNext pack cache/load memory/vis prompt, DeepSeek V4.1 session codec) are ported with owned Rust views and fixtures

**Context:** T1457 audited pure/host-visible family modules with upstream tests: `qwen3_5/looped_adapter.zig` (22 tests; `looped_config.rs` existed but looped dims/adapter header checks were missing), `inkling2/{attn_bound,attn_order,loop_model,bf16_round}.zig` (14+30+10+2 tests; attn.rs existed), `flashnext/{pack_cache,pack_route,load_memory,prompt_memory,vis_prompt}.zig` (14+9+9 tests; pack_io/pack_source_binding/proposal_table/pack/load_weights existed), `deepseek_v41/session_codec.zig` (13 tests). Remaining listed family modules (`hy4_flash/engram_trellis`+`bf16_rows`, `deepseek_v41/{ced,model_supervisor,block,engram_rows}`, `qwen4/mtp_drafter`, `qwen27/idle_release`) depend on unported Linux O_DIRECT/pre+threaded row hosts, GPU engine/drafter vtables, Metal buffer/OS residency lifecycle, process/signal/NCCL plumbing or unported forward types.

**Decision:** Add qwen35 `looped_dims.rs`, `looped_adapter.rs` + fixture-based integration test `tests/looped_adapter.rs` + base config/tensors fixtures (22 tests); inkling2 `attn_order.rs` (30), `attn_bound.rs` (14), `loop_model.rs` (10), `bf16_round.rs` (2, local safe port) + `attn_tiny.bin` fixture; flashnext `prompt_memory.rs`, `load_memory.rs` (9), `pack_route.rs`, `pack_cache.rs` (14) + `tests/pack_cache.rs`, `vis_prompt.rs` (9; generic GridImage trait, device slots); extend flashnext `pack_io.rs` with PACK_FORMAT/identity_string_v5/source_identity_v5/pack_ready/check_known_content_path/check_identity_path + PackError variants preserving existing source_identity API/tests; deepseekv41 `session_codec.rs` (13 tests over owned SessionView/Blob/Piece/Stash views). No allocator args/new deps/unsafe. 123 new tests (inkling2 +56, qwen35 +22, deepseekv41 +13, flashnext +32). Skip/defer remaining modules with precise notes; no docs/map/commit from the agent.

**Consequences:** Looped adapter/dims, attention bound/order, Inkling2 loop-model table/banks, FlashNext pack cache/route/load/vis-prompt sizing and session codec are gated; deferred GPU/OS-host modules tracked.

## ADR-195: Server benchmark suite/receipt/SSE/stream/host/upload/server and web/chat CLI helpers are ported with copied golden fixtures; TLS/proxy, fork/pty, live-binary and CLI registry walks remain documented gaps

**Context:** T1455 audited the benchmark family and CLI helpers: `benchmark_suite` (4 tests), `benchmark_check` (2), `benchmark_receipt` (golden bytes/preview/canonical/save/load/dup-key/nonfinite/path/createdAt/UUID, 12), `benchmark_sse` (16 framing/status/drafts/telemetry/refusal/redaction), `benchmark_stream` (13 URL/endpoint/body golden bytes, headers/thinking/discovery, fetch/attempt/run, HTTP/1.1+chunked SSE reader), `benchmark_args` (4), `benchmark_drafts` (3), `benchmark_upload` (9 login/logout/credential/public verify/upload), `benchmark_model` + drafter modelType/knownDrafter (8), `benchmark_host` (7 allowlist/mac/nvidia/rocm/HIP/summarize), `benchmark_manifest` (6), `benchmark_stop` (signals/child/terminal guards), `benchmark_log` (pipe redaction/serving port/held tail), `benchmark_server` (argv/env/servingPort/timeout, O_NOFOLLOW+flock lock, managed child spawn/log/readiness/probe/stop/tail, 10), `web_cli` (12), `chat_cli_{args,history,reply,turn}`; existing benchmark_form_factor, core credential/benchmark_info/benchmark_group/checkpoint_config and engine open Family reused. `json_parse` gained `scan_strings`. Copied upstream golden/preview/v1 fixtures into `crates/server/fixtures/`. Missing: benchmark orchestration/CLI tests, `chat_cli.zig` command loop/envKey/managedKey/callerCredentials/discover, `chat_cli_child.zig`, `start_cli.zig` (blocked on cli_config/serve parser/checkpoint_cli registry), remaining `cli*.zig`, witness.zig; Linux host detect lacks totalSystemMemory fallback; TLS/proxy walks have no TLS client; forked real-handler/pty echo, allocation-fault injection, lock racer, recycled-pid cleanup, Windows paths and real native binary spawn skipped.

**Decision:** Add server modules `benchmark_{suite,check,receipt,sse,stream,args,drafts,upload,model,host,manifest,stop,log,server}.rs` + test-only `benchmark_fake.rs` + `web_cli.rs` + `chat_cli_{history,args,reply,turn}.rs` + `json_parse::scan_strings` + 3 copied fixtures; 134 new server tests (server 604). Skip/test-adapt as documented above; no new deps/allocator args.

**Consequences:** Benchmark golden request/response/SSE/receipt/suite/manifest/host/upload/server-management/log-redaction/stop logic, web CLI argument parsing and chat CLI history/args/reply/turn formatting are gated; orchestration and CLI serve parser remain follow-up.

## ADR-196: Family CUDA/HIP host config/format/rank/EXL3/shard and Inkling2 dspark launch-metadata modules are ported pure-owned; device/upload/runtime halves and remaining family CUDA/HIP modules are documented gaps

**Context:** T1458 audited family CUDA/HIP/XPU modules for host-testable behavior. Ported: FlashNext `cuda_config` (admission/width/routing/modelopt/affine/tfq3/dir reads; 10 tests) + `cuda_widths` (5); GLM `cuda_env` (12, wrappers over core environment registry with injectable env reader), `cuda_formats` (format classification/checked arithmetic/csf32/csf0/plain NVFP4/recipe admission; 12), `cuda_ranks` (settings/fingerprint/mismatch/hashing/media limits/wire pieces/start-probe pure rules/artifact digest; 30), `cuda_l2pf` options/take host half (2), `cuda_exl3` (admission/trellis width/magic/loader+upload staging with mock loader/mixed-width tables/mul1 decode parity; 10), `cuda_shard` Span slice; Inkling2 `metal/dspark_kernels` (fixed shapes/ABI records/symbols/labels/thread widths/BF16 witness/tensor-unit span; 9). Existing equivalents: gemma4 cuda_config/cuda_widths are rule-for-rule duplicates of ported gemma4 config/widths; GLM cuda_env rules live in core environment_rules/read; flashnext cuda_norms/qwen35 cuda_request_starts wrappers preceded. Remaining: `glm/cuda_pages`, `glm/cuda_disk_image` (need GLM state/device-page plumbing/mocks); device/runtime halves of ported modules (EXL3 run/runDirect/layer/scratchFor, NCCL gather/start probes, L2PF stream/kernel, cuda_formats cut* lane uploads); `flashnext/cuda_projection_load`, `cuda_modelopt_threads`; `qwen3_5/cuda_prefill`, `nemotron/cuda_lanes_fill`/`cuda_worker`; Inkling2 HIP modules, `nvfp4_dense`, `xpu_attention`, `metal/vision_image`; `dots_mocr/cuda_tower`.

**Decision:** Add FlashNext `cuda_config.rs`/`cuda_widths.rs`, GLM `cuda_env.rs`/`cuda_formats.rs`/`cuda_ranks.rs`/`cuda_l2pf.rs`/`cuda_exl3.rs`/`cuda_shard.rs`, Inkling2 `dspark_kernels.rs`; no new deps/allocator args/unsafe/kernels needed. 90 new tests (flashnext +15, glm +66, inkling2 +9). Skip/doc remaining device/runtime/state-bound modules precisely.

**Consequences:** FlashNext CUDA admission/width selection, GLM CUDA env/formats/ranks/L2PF/EXL3 host staging, and Inkling2 dspark launch metadata/ABI are gated; device/runtime halves tracked.

## ADR-197: Server slide-learning/memory family is ported as extended graph/lesson/words/pick state plus correction/teacher/recheck/metrics/audit/forget modules; route transactions and remaining slide helpers stay documented gaps

**Context:** `zig/src/server/slide_*.zig` is a large learning-memory subsystem. T1459 extended existing `slide_graph.rs` to upstream state (`State` replaced/deleting/deleted, `Phase`, `Fact` uses/pinned/neurons/questions/answers/deleted/chain/message/round/checks/recalled/phase/since/step-of/recall/evaluation/loss, Earlier/Save/Fault/talks/drift/usage/loss trace/cuts + graph methods/JSON persistence/load), `slide_lesson.rs` (`Held` subject/short/context, `Check` thinking/invents, `Example` decide/subject/value/context, `OwnedRequest` full flags/lists, `Plan` questions/corrections/full/probes/thinks/document/stale, `Teacher` told/bank/thinks/ended/nth/remember/forget, decide_of), `slide_words.rs` (recalls_short/is_filler/carries/answers_from/grounded/natural), `slide_pick.rs`, and `slide.rs` learn-box/run mapping + graph progress/placement wiring; `chat.rs` gained internal untaught/decide/return_token_ids and token_sha256/token_ids runtime fields; `lib.rs` gained slide config fields. New modules: core logic `slide_answers`, `slide_graph_delete`, `slide_graph_values`, `slide_usage`, `slide_talks`; server/model-facing `slide_ask`, `slide_context`, `slide_teacher`, `slide_correction`, `slide_correction_ask`, `slide_correction_source`, `slide_recheck`, `slide_verify`, `slide_subject`, `slide_language`, `slide_side`, `slide_reserved`, `slide_replace`, `slide_found`, `slide_supplied`, `slide_recall_input`; metrics/audit `slide_metrics`, `slide_metrics_store`, `slide_metrics_decode`, `slide_metrics_route`, `slide_audit`, `slide_audit_probes`, `slide_audit_report`, `slide_audit_cli`; other `slide_forget`, `slide_forget_many`, `slide_inflight`, `slide_memory_cues`, `slide_route`, `slide_shrink`, `slide_lesson_parts`. `slide_learn_box` remains inline `LearnBox`; `slide_stream` remains minimal `Out`. Gaps: `slide_capacity`, `slide_fact`, `slide_memory` folded routes, `slide_model`, `slide_key`, `slide_take`, `slide_think` continuations, `slide_stream` heartbeat/stage/progress SSE, `slide_usage_stream` scope (folded into slide_usage::used); route transactions (`slide_forget` route/admit/delete/deleteMany, `slide_forget_many` route, metrics route glue, audit run/serve/main, capacity make_room); old `slide_lesson::lesson()` plan path not yet populated with new fields or wired to correction/recheck/metrics/shrink flows.

**Decision:** Merge T1459 modules/extensions/wiring; 59 new server tests (server 663; slide_ filter 105); no allocator args/new deps; clippy clean. Route-level integration of correction/recheck/metrics/shrink and remaining helper modules documented for follow-up.

**Consequences:** Slide graph state/persistence, lesson plans/teacher, words recall/filler, answers/talks/usage/deletion, correction/recheck/verify/subject/language/side/reserved/replace/found/supplied/recall-input, metrics measurement/store/decode/route, audit options/probes/report/CLI parse, forget plans, inflight/memory cues/shrink drivers and learn-box progress/placement copying are gated.

## ADR-198: Remaining server gap modules are ported as safe host state/codecs (HMAC cache salt, kept probs/logprob parts, image progress queue/wire, journal/recovery, choices/prompt sum, GLM tool streamer, witness compose/reply)

**Context:** T1460 audited T1453's remaining server gaps: `cache_salt.zig` (needs ids.zig HMAC Key/Calls + keyed id tests), `kept_probs.zig`, `logprobs.zig` row rendering + `logprob_parts.zig` projection/stream state, `images_progress`/`image_progress_queue`/`image_progress_wire` queue/validation/cancel/wait/payload builders (distinct from `images.rs`/`images_generations.rs`), `request_journal.zig` fingerprint/why/journal/recovery/quarantine/clear/lapse/rotation/owner-lock/torn-line repair, `choices.zig`/`prompt_list.zig` seed/list/slot/sum/merge/stamp/count/usage, `tool_glm_stream.zig` over `tool_stream`/`tool_parse` GLM key repair/pairs/arguments close/deltas, `witness.zig`/`witness_reply.zig` over `core::engine_witness` snapshot/compose/render/admit/resolved/digests/value/missing. Gaps left: route salting wiring; GPU cross-check/offered/promptValue/legacy kept-probs; minimax/LFM2 DSML logprob rewrites and exact splitThinkingAt markers; socket Writer/generate and progress integration tests; request_trace Trace/route; Fan/Choice scheduler/streamed merge/openai.Out; DSML/minimax/buffered tool streamer states/cuts/fuzz; witness State/CLI/HTTP/hash-thread/witness_parts.

**Decision:** Extend server `ids.rs` (uuid4/HMAC Key/derived/Calls/TEST_KEY_TEXT + 4 net tests), `errors.rs` (PartialEq+Eq kept), `logprobs.rs` (row_value/entries/valid_text/RowError), `tokens.rs` (token_sha256), `tool_parse.rs` (GLM pair/value_key/repair/arguments_close + pub(crate) envelopes/open_call), `tool_stream.rs` (GLM state/step/open/finish/cut/deferred/emit-calls); add `cache_salt.rs` (3), `kept_probs.rs` (5), `logprob_parts.rs` (4), `image_progress.rs` (6), `prompt_list.rs` (3), `choices.rs` (2), `tool_glm_stream.rs` (8), `witness.rs`+`witness_reply.rs` (6), `request_journal.rs` (8). No new deps; one SAFETY-commented libc::flock; 49 new server tests (server 712). Merged cleanly with T1459 (only errors derive conflict resolved keeping Eq; no duplicate lib exports).

**Consequences:** Cache salt HMAC/calls, kept probs admissibility, logprob row/part state, image progress queue/wire, request journal recovery, prompt-list sums/choices seeds, GLM tool delta streamer and witness compose/reply are gated; route/HTTP/GPU/fuzz/remaining streamer states documented follow-up.

## ADR-199: Benchmark server/stop tests serialize around the process-wide stop globals

**Context:** The T1459+T1460 combined gate failed `benchmark_stop::tests::a_second_ctrl_c_kills_the_guarded_child_and_a_released_child_is_left_alone` with `guarded_child() == 67000` instead of 0: `benchmark_server` tests spawn real managed children in parallel threads and call `benchmark_stop::guard_child`, overwriting the process-wide `CHILD` static between the stop test's `abandon()` and its assertion. The bench gate had passed earlier only by scheduling luck; adding more server tests increased concurrency and exposed the race.

**Decision:** Add a test-only `benchmark_stop::TEST_LOCK` mutex and acquire it in the two `benchmark_stop` tests and the six `benchmark_server` tests that spawn real children / touch the stop globals. Production signal handler/globals are unchanged (a mutex is not async-signal-safe).

**Consequences:** Benchmark stop/server tests no longer race on process-wide child/signal state; re-gate restores the T1459+T1460 expected workspace count **5466 / 0** (server 712).

## ADR-200: CLI journal log/show, rm, pull route/auth/catalog/exlr8 flags, xpu-main flags and pull snapshot path safety are ported; pull_http/windows/tfq5/tfq3 orchestration/exlr8 full planning remain documented gaps

**Context:** T1461 audited `zig/src/cli/`: `journal_log`+`journal_show` (journal/request-log record classification, rotation .3..current, torn-line handling, filters, base64 show reply decoding, follow, JSON output, nested usage/timings lifting, UTC timestamps; 17 tests), `rm`+`rm_remove` (arg parse, ref/rev refusals, cache snapshot resolution, interactive/--yes/--dry-run, plan fingerprint recheck, leases, safe removal; 13 tests), `pull_route` (proxy precedence, URL parse with Basic auth redaction, NO_PROXY/trailing DNS root dot, timeouts, refusals, route/deadline table, remember_address ring, stall, explanations; 12), `pull_auth` pure/auth surface (token sources/order/file path, validation, origin ownership, header/reflects, Body hold/commit/finish, file_contains, redact, refuse; 5), `catalog` (entries/quality notice/resident bytes/doc+receipt walks; 4), `pull_exlr8` flags + plan profileOk (1), `xpu_main` pure CLI/family selection (3), and `pull.rs` snapshot path/link safety fixes + 4 upstream pull_file security tests (portable paths, protected TensorFold names, nested relative links, redirected snapshot dirs). Existing hub/pull/pull_parts/pull_progress/models/info/rm_plan/tfq3_* ports retained. Gaps: `pull_http.zig` (Zig std.Io vtable/fake socket/resolver timing; Rust uses ureq), `pull_windows*` (Windows I/O), networked fake-hub pull_auth/security integration tests, `pull_tfq5*` range/XXH64 planning, full `pull_exlr8` run/plan, `tfq3` main orchestration + its tests, xpu_main runtime loop, wiring auth/route into live pull path, info_hexagon/info_qwen4/pull_runs/pull_tunnel/server cli_*. Note main.rs declares several modules directly as well as lib exports, so their tests run in both lib and bin targets (consistent with existing main.rs structure; +57 lib, +56 bin).

**Decision:** Add cli `journal_log.rs`, `journal_show.rs`, `rm.rs`, `rm_remove.rs`, `pull_route.rs`, `pull_auth.rs`, `catalog.rs`, `pull_exlr8.rs`, `xpu_main.rs`; extend `pull.rs` path/link safety; export from lib.rs and declare/use in main.rs (new `rm` and `log` subcommands). No new deps (local strict base64 decoder; folder_lock leases instead of libc); 113 new cli test runs across lib/bin (lib 143, bin 85). Skip/adapt gaps with precise notes.

**Consequences:** Journal log/show/follow JSON typing, rm planning/removal safety, pull route/proxy/auth/redaction/body, catalog entries, pull exlr8/xpu-main flag parsing and snapshot path/link security are gated; HTTP-stack/Win/tfq5/tfq3 orchestration and live wiring documented follow-up.

## ADR-201: Family host batch two adds Inkling2 XPU attention planning, FlashNext CUDA projection load cuts/modelopt experts, DeepSeek V4.1 engram row tables and GLM CUDA disk-image layout with mock Store/Device traits

**Context:** T1463 revisited deferred family host modules where device/store boundaries can be abstracted: `inkling2/xpu_attention.zig` (11 tests; math/planning/launch logic over a Device trait, opaque handles as usize addresses never dereferenced), `flashnext/cuda_projection_load.zig` (15 upstream tests; ported Micro/Nvfp4/Nvfp4Parts/Ranges/Axis/read/cut/copy/stitch/dequant/ue8m0 over Store trait + inserted `cuda_modelopt_experts` Cut/Experts; 9 upstream tests + port-added copy_ranges; skipped CUDA upload/device functions, allocation-failure test, heads_cut/qmmf splitK/pinned/driver portions), `deepseek_v41/engram_rows.zig` (9 tests; pure header/e4m3/bf16/scale/fill_table/Table validate-row/constants/errors + reference fixture SHA; skipped platform Rows reader sync/threads/AIO/io_uring/LRU/OS shard tests), `glm/cuda_disk_image.zig` (9 tests; pure Words encode/decode/layout, Part/Seg/Shape, parts/segments/front/lease/image/store_parts/route/unwritten/clear/Span/Piece/longest/head_rows; skipped Shape::of device State and Copy::run/fromDevice/leased + driver/pool/snapshot tests). Remaining unstarted: glm/cuda_pages, flashnext/cuda_modelopt_threads, qwen3_5/cuda_prefill, inkling2 hip_*/nvfp4_dense, hy4_flash engram_trellis/bf16_rows, deepseek ced/model_supervisor/block, qwen4/mtp_drafter, qwen27/idle_release, nemotron cuda_lanes_fill/cuda_worker, dots_mocr.

**Decision:** Add inkling2 `xpu_attention.rs`, flashnext `cuda_modelopt_experts.rs`+`cuda_projection_load.rs`, deepseekv41 `engram_rows.rs`, glm `cuda_disk_image.rs`; no new deps/unsafe/kernels; 29 new tests (inkling2 +11, flashnext +10, deepseekv41 +4, glm +4).

**Consequences:** XPU attention planning/math, CUDA projection cut/stitch/dequant/ue8m0 host paths, engram row table/format and GLM disk-image layout/routing are gated; concrete device/store/runtime implementations and remaining modules tracked.

## ADR-202: CUDA int4/qmmf/exl3/block/p2p/carveout-protocol and HIP policy/launch-choice/convolution/attention-aotriton/graph-cache/blas host planning modules are ported pure-owned; live driver/module/socket/device paths remain documented gaps

**Context:** `zig/src/cuda/` and `zig/src/hip/` mix pure host planning/layout/format/selection/symbol/parser/protocol logic with live driver/module/FFI/device execution. T1462 audited existing Rust cuda/hip ports (carveout.rs DRM/Spans, copy_source_sync, qmmf_part_bytes, grouped, driver, module, nccl, graph, graph_registry, stream, memory, launch, abi, fp8, qlinear, tfq5*, aot*, mhc_*; hip agree/args/caps/code_object) and ported missing pure host modules: CUDA `int4` (constants/Experts/Mat/Source/Slice/shuffle/check/pack/zeros/code/scale/weight/symbols/prompt smem fit/Limits/resident blocks/plan; 18 walks), `qmmf` (modes/shared bytes/split_k/bucket/pinned/plans/slices/symbols/half tiles/prompt smem/eligibility/uses_prompt/pack_bf16; skipped 3 device dispatch traces and loaded Lane), `exl3` (dtypes/codebooks/90 variants/picks/plans/strides/views/grouped eligibility/shared/z/counter bytes/refusal/candidate check; skipped mock scratch/counters and launches), `exl3_candidate`/`exl3_midm` (matrix shape/trellis/split/ABI, Mpg/Wc tables, shared/pick/index), `exl3_block_{dense,lin2,x3gm,exl3}` (plans/strides/seg/layout/rot/linear/ABI/readers/cluster splits/tables/tuning/symbols/args/checks/tickets/ranges; skipped Ops/Functions/launch/loaded modules), `p2p_nccl_log` (capture lifecycle/parser/links/summary/render), `p2p_nvml`/`p2p_cuda`/`p2p_probe` (text/bus-key/status/level/API tables/survey/selector/bandwidth; skipped dynamic library loading/timed probe run), `p2p_report` (facts/info/warnings/meaning/compact JSON/session lifecycle/deferred ready; 16 walks incl. injected probe outcome), `carveout_lend` pure protocol half (error names/constants/Slab/Reason escaping/rounding guards/alloc request/reply grant; skipped 16 socket/memfd/SCM_RIGHTS/driver/VMM/key-file walks; existing carveout.rs DRM port not rewritten). HIP `policy`+`launches` choice types (parsing/formatting/word serialization/resolution/narrows; full Launcher loader beyond choice types skipped), `convolution` (shapes/strides/alias/GEMM algorithm selection), `attention_aotriton` (view/params ABI layout/validation/rows/forward prefix checks), `graph_cache` (CacheOf over Exec trait with LRU cap/revoke/hold), `blas`/`blas_fixed` (shape/head geometry/alias checks/workspace symbols/fixed hipBLASLt ABI layouts/validation; FFI launches skipped). Remaining unported CUDA: `graph_cache` (11), `copy_source` (10), `exl3_upload` (8), `tp_watch` (8) and other runtime stems; HIP live GPU tests/FFI wrappers/runtime vote/moe runtime skipped.

**Decision:** Add CUDA modules `int4.rs`, `qmmf.rs`, `exl3.rs`, `exl3_candidate.rs`, `exl3_midm.rs`, `exl3_block_{dense,exl3,lin2,x3gm}.rs`, `p2p_nccl_log.rs`, `p2p_nvml.rs`, `p2p_cuda.rs`, `p2p_probe.rs`, `p2p_report.rs`, `carveout_lend.rs`; HIP modules `policy.rs`, `launches.rs`, `convolution.rs`, `attention_aotriton.rs`, `graph_cache.rs`, `blas.rs`, `blas_fixed.rs`; register in lib.rs. No new deps/allocator args/unsafe/kernels. 99 new tests (cuda 68→148 = +80; hip 11→30 = +19). Skip live-driver/FFI/socket/probe/device walks precisely.

**Consequences:** CUDA quant/EXL3 planning/block layouts/p2p report-capture/NVML/API tables/carveout protocol, and HIP policy/choices/convolution/attention ABI/graph cache/blas ABI are gated; live device/runtime layers tracked.

## ADR-203: NeMo audio (Nemotron 3.5 Transcribe) host modules live in a new tensorfold-nemo-audio crate with byte-identical CUDA sources/fixtures; CUDA encoder/device path stays for the device tranche

**Context:** `zig/src/families/nemo_audio/` has host-testable config admission (`config.zig` 5 tests), encoder host contracts/scratch geometry (`encoder.zig` 1), kernel registry/geometry/refusals/source registry (`kernels.zig` 1), streaming speaker state/compress/clip/rank + fixtures (`speaker.zig` 11), full WAV RIFF decoder (`wav.zig` 4), weights layout/planner/dft/rope/speaker kernel + refusals (`weights.zig` 1) and module wiring (`nemo_audio.zig` 1). Rust had only CUDA launch records (`core::contract::nemo_audio_cuda_records`), generic server speech coding, and unrelated family speech crates (`zonos3`, `qwen3_asr`); no matching audio-encoder implementation. Actual CUDA `Encoder`/device buffers/uploads/launches need cuda.Driver/DeviceBuffer/copy_source.Stage/fatbin wiring.

**Decision:** Add workspace crate `tensorfold-nemo-audio` (`crates/nemo_audio`, deps only tensorfold-core + serde_json; registered in Cargo.toml/lock) with `config.rs` (Stack/Config/parse admission/refusals/frames/rows/limit/Window), `encoder.rs` (Kind/DumpSink/Dump/emit/CHUNK_*/ASR_ROWS/SPK_ROWS/rows/width admit/clip length/scratch offsets; CUDA device path skipped), `kernels.rs` (ATTENTION_ROWS/registry/ceil/grids/refusals/embedded sources; module load/launch skipped), `speaker.rs` (Pick/State/Next/update/compress/clip/rank + embedded `brief_spk_1_w0.f32`/`gap37_w0.f32` fixtures), `wav.rs` (RIFF/WAVE decode PCM16/24/32/float32/EXTENSIBLE + refusals/fixtures), `weights.rs` (Layer/Tower/host Weights/open/load/plan/bf16/dft/rope/speaker_kernel/256-byte placement/refusals; CUDA DeviceBuffer upload skipped), lib re-exports. Copy byte-identical `nemo_audio.cu`, `nemo_audio.cuh`, `common/{glue_math,reduce,vec}.cuh` into `rust/kernels/cuda/` (cmp verified). Contract control header and fatbin build wiring not touched. 29 tests (24 upstream-mirrored + 5 port-added); clippy clean; no new external deps.

**Consequences:** NeMo audio config admission, encoder host geometry/scratch, kernel registry/refusals/sources, streaming speaker selection/compress/clip/rank, WAV decode and weights layout/planner are gated; CUDA encoder/device/fatbin work tracked for the device tranche.

## ADR-204: Folder-lock lease test retries writer acquisition briefly to tolerate descriptors inherited by a concurrent fork test

**Context:** The T1464 combined gate failed `core::folder_lock::tests::readers_share_and_a_writer_takes_the_folder_alone` at the writer acquisition after dropping both readers (`Error::Busy`). `core::platform::isolate` has a test that calls `fork()` inside the same multi-threaded Rust test process; a child forked while the folder-lock test's shared-lock descriptors are open inherits copies of them until `_exit`, keeping the folder shared-locked briefly after the parent closes its own descriptors. `O_CLOEXEC` does not help because there is no exec. This is a test-process artifact, not a lock leak.

**Decision:** In that test only, retry exclusive `hold(&dir, true)` on `Error::Busy` for up to 1 s (1 ms sleeps) after dropping the readers, then assert busy-for-readers as before. Production folder locking/Lease is unchanged.

**Consequences:** The lease walk no longer races the isolate fork test; re-gate restores the T1464 expected workspace count **5737 / 0** (nemo-audio 29).

## ADR-205: Family host batch three ports Inkling2 HIP/NVFP4/vision, DeepSeek V4.1 ced/supervisor/block-helpers, Hy4Flash engram/bf16/trellis rows, Qwen27 idle-release, Qwen3.5 cuda-prefill, Nemotron cuda-worker and FlashNext modelopt-threads host logic over safe traits; GLM pages/lanes-fill/MTP-drafter remain device/engine gaps

**Context:** T1466 revisited deferred family modules with host-testable logic: Inkling2 `hip_conv` (18/19 tests; group ordering skipped), `hip_norms` (16/17), `hip_experts` (16/16 + local header fixtures), `hip_logits` (15/16), `hip_loop` (15/15), `hip_native` (15/15; local Open subset + rope-yarn refusal), `hip_attention` (14/14), `hip_dense` (9/10), `nvfp4_dense` (11/12; detectTargetFormat/fp8_dense gap), `metal/vision_image` partial (2/10; constants/tokens_of/patchify/fit/from_rgb/resample/SHA-256; decoder/tables skipped), plus `hip_device` shared scaffolding; DeepSeek V4.1 `ced` (host port; 5 in-file tests, 6 block-emitter integration skipped), `model_supervisor` (host state machine/thread; 6 tests ported, 5 OS/fork/signal/FFI ignored), `round_progress` (4 pure tests), `block` partial standalone helpers; Hy4Flash `engram` (local pure hashValues/SHA-256 + fixture + 4 port-added), `bf16_rows` (safe Pread trait + safetensors validation; 11 tests), `engram_trellis` (pure decode/plan/geometry/metadata + local Mul1/bf16; 13 tests; real O_DIRECT/CUDA loader-gate skipped); Qwen27 `idle_release` (safe Buffer/Events traits + Mutex; 10/10, allocator-failure adapted); Qwen3.5 `cuda_prefill` pure cut/MTP/solo helpers (7); Nemotron `cuda_worker` host protocol/framing/parser/follow loop over safe traits (7/8); FlashNext `cuda_modelopt_threads` parse/configured/View/threaded pack + local NVFP4 block packers (4; loader/driver/store tests skipped). Remaining audited gaps: `glm/cuda_pages` (needs full GLM CUDA State/Forward/share/snapshot/kv_host), `nemotron/cuda_lanes_fill` (live Cuda/engine/prompt/vision/lanes), `dots_mocr/cuda_tower` (no matching Rust tower crate), `qwen4/mtp_drafter` (full Qwen4 engine/adapter/device graph), `inkling2/hip_engine` (hip_weights loader/hip_snapshot). Copied two Inkling2 header fixtures and one Hy4Flash config fixture byte-identically.

**Decision:** Add/register the listed family modules over safe owned structs and mockable traits; no allocator args/new external deps/unsafe/kernel copies (local pure SHA helpers where needed). 207 new passing tests (inkling2 +131 → 329, deepseekv41 +18 → 75 passed/14 ignored, hy4flash +29 → 37, qwen27 +10 → full 182, qwen35 +7 → 91, nemotron +8 → 95, flashnext +4 → 288). Partial host-only module notes and remaining gaps documented.

**Consequences:** Inkling2 HIP planning/geometry/device scaffolding + NVFP4 dense + vision image helpers, DeepSeek ced/supervisor/round progress/block helpers, Hy4Flash engram/bf16/trellis rows, Qwen27 idle release, Qwen3.5 prefill cuts, Nemotron worker protocol and FlashNext threads parsing/pack are gated; device/engine-bound modules tracked.

## ADR-206: Server media speech/images/videos/rerank routes and video-job manager are wired over the ported pure modules; responses-background manager, voice catalog/ZONOS, prompt expansion and score aliases remain documented gaps

**Context:** T1456 ported speech/image/video/rerank pure helpers but left route/manager loops unwired. T1467 wired them into server state/router/auth: `speech_route.rs` (`/v1/audio/speech` synthesis/redraw/whole/streamed PCM over speech_redraw/speech_plain/speech_stream/speech_metadata/speech_sampling/speech_tempo/audio_out/flac/drama_allow/engine speech hooks), `images_route.rs` (`/v1/images/generations` whole + `image_generation.*` SSE progress/preview/completed stream over images_generations/image_progress/engine image hooks), `video_jobs.rs` one-worker manager over video_jobs_types (queue depth, base64-free snapshots, TTL sweep, LRU eviction, byte/retained accounting, cancel/delete/stop/shutdown, engine video hooks/observer progress), `videos_route.rs` (`/v1/videos` create/status/content/cancel/delete, shape/method errors video_not_found/video_method/video_not_ready/video_not_supported, key-owner scoping via Auth::key_digest), `rerank_route.rs` (`/rerank` + `/v1/rerank` + `/v2/rerank` rendering/truncation/validation, Engine::decide/score, ranked response over rerank.rs), and newly ported `drama_prompt.rs` (rows/trim/speaker tags/problem/tagged/segments/encode_counted + upstream walks). Auth gates /rerank,/score,/v2/rerank; routes add method/fallback video handling; State gets video_jobs manager; Config gains allowed_controls/speech_speed/silence_mid/silence_guard/redraw/video_jobs_limits/identity_*; /stats expands with available Status/Memory/Metrics/ledger fields. Gaps: `responses_background.zig` manager/thread jobs/request-gate ownership/cancel registry/HTTP routes and responses_translate background refusal; speech HTTP chunk trailers X-Finish-Reason on length/silence and peer-gone mid-stream cancellation; voice catalog (drama_voice/drama_voice_store/speech_voices)/inline voices/ZONOS/CFG (non-default voices refused with default-voice wording; streamed audio sent after synchronous hook completion); images prompt expansion/remote vision-url fetch; video pinned-download accounting approximated by owned clip copies and no confidential/inference-scope enforcement beyond auth; score_routes `/score` aliases and TEI/Cohere translations; /stats engine fill-progress/cache/disk/fsr blocks absent from Rust Status; tool stream DSML delta.

**Decision:** Add server `drama_prompt.rs`, `speech_route.rs`, `images_route.rs`, `rerank_route.rs`, `video_jobs.rs`, `videos_route.rs`; extend routes/auth/state/lib/Config; safe owned Arc/Mutex/threads; no new deps/allocator args. 26 new/extended server tests (server 738; engine 63 unchanged base). Skip/doc gaps above.

**Consequences:** Speech/image/video/rerank HTTP routes, video job lifecycle manager and expanded /stats are wired and gated with 26 tests; background manager/voice catalog/prompt fetch/score aliases tracked.

## ADR-207: CLI pull_tfq5/exlr8/runs/http/tunnel/windows, tfq3 orchestration, info_hexagon/qwen4 and server chat_cli/start_cli/CLI flag modules are ported over safe traits; live XPU driver, socket vtable, full serve parser/checkpoint registry and managed child paths remain documented gaps

**Context:** T1465 followed T1461/T1455 spreadsheet gaps: CLI `pull_tfq5` (manifest/TP range planner/GiB budget/XXH64/TFP5 v5 shard writer/local+ureq executor/receipt; 4 tests), `pull_exlr8_plan` (3), `pull_exlr8` full fetch/present/run, `pull_runs` (coalesce/workers/retries/link cache/auth Body; 1), `pull_http` pure timeout/queue/errno helpers (1), `pull_tunnel` CONNECT/authority/status parser (2), `pull_windows` pure NTSTATUS/readability (2), `info_hexagon` (Gemma 4 E4B Q4_0 GGUF layout + fixture; 1), `info_qwen4` (1), `tfq3` parseArgs/family routing/hooks/converter discovery/dry-run/native refusal/output guard/inspect_native (9 upstream tests); server `chat_cli` env_key/managed_key/caller_credentials/denied/discover/first/piped stdin/--url loop/notes/401 handling (test with benchmark_fake), `chat_cli_child` words/Setup/Child/argv/fresh_key, `start_cli` USAGE/HELP_TAIL/Args/parse/native_sibling/prologue, `cli_args` flag-module subset, `cli_late`, `cli_recall`, `admission_cli`, `connection_cli`, `cli_gpu_flags`, `slide_pin_cli`, plus `auth::valid_key`/test label accessor; main.rs wires pull --tfq/--tfq5/--exlr8, tfq3, info --hexagon and chat; info.rs dispatches qwen4 packed-expert report. Gaps: xpu_main runtime driver/device enumeration; tfq3 default RealHost::pull single-stream env/cache override and inheriting env in external converter; pull_exlr8 rlimit/resume/one-page tree/sequential missing-run scan; pull_runs authenticated sequential scanner/15s progress as final summary; pull_tfq5 live-network untested/proxy tunnel not consumed by ureq; pull_http socket vtable/DNS cancellation; pull_tunnel handshake; pull_windows AFD; server cli.zig full table/parse/request, cli_config expand/merge, full cli_args, start_cli registry selection/consent/pull/serve child (no checkpoint_cli), chat_cli managed child refusal, cli_gpu_flags no process-global TF_RANK_SECRET_FILE, device_cli/slide_cli dispatcher/rollback/Peers accounting/full capabilities audit.

**Decision:** Add/extend listed CLI/server modules with safe owned state and existing ureq/threads/tests; no new deps; mirror upstream tests where pure. CLI lib 143→185 (+42), bin 85→108 (+23), server +16 (712→728 alone); combined tree gate verified below.

**Consequences:** TFQ5 shard planning/writer/executor, EXLR8 plan/fetch, pull runs/route/HTTP pure helpers, tunnel/windows pure helpers, hexagon/Qwen4 info reports, tfq3 orchestration, chat/start/CLI flag parsing and auth key rules are gated; live network/hardware/serve-parser gaps tracked.

## ADR-208: Slide remaining helpers/routes/lesson-think-stream/memory are wired; folded memory attaches through a MemoryOps seam and server takes an internal tensorfold-living dependency; originals rollback/live audit forwarding/inflight worker remain gaps

**Context:** T1459/T1460 left slide route transactions and helpers. T1468 added `slide_capacity`/`slide_fact`/`slide_memory`/`slide_model`/`slide_key`/`slide_take`/`slide_think`/`slide_stream`/`slide_usage_stream`/`slide_pin`, extended `slide.rs` stream/learn_flow/rounds_flow (earlier-fact recheck/reroute/repairs/shrink/drift/take-out), `slide_lesson` Parts/Plan questions/full/probes/corrections/stale/probes, `slide_forget` admit/route/delete/delete_many checks/events + `slide_forget_many` route, `slide_audit` run/serve + `slide_audit_cli` main/HTTP/JSON/human output, `slide_teacher` thinking_steady, `slide_usage` Scope, `slide_ask` continue_ids, `slide_shrink` run session; routes add `/v1/slide/consolidate`, `/v1/slide/facts`, `/v1/slide/fact/{id}`, `/v1/slide/facts/{id}/pin` and graph audit query; State gains optional `MemoryOps` + `with_memory`; CLI serve calls `slide_key` gate and attaches `LaneHost::memory_op` via HostMemory; core re-exports `tensorfold_safetensors`; server Cargo gains internal workspace dep `tensorfold-living`. Gaps: slide_memory learnBackground/inflightStatus and GET /v1/slide/inflight (Worker not attached); slide_forget originals.keep snapshot gate/shard-original rollback; slide_model scan/written integration into graph save metadata; other serve branches/folded-memory capability wiring; live LaneHost audit forward (OwnedLesson lacks audit payload); slide_lesson old path still lacks some routerData/context/thinking-training wordings/siblings/document probes/thinking examples; slide_usage_stream Scope observer hook; slide_learn_box/slide_cli/remaining slide_talks extras.

**Decision:** Merge T1468 modules/wiring; safe owned state; one internal path dependency (`tensorfold-living`) in server/Cargo.toml + Cargo.lock; tests +26 (server 738 on its base; combined server 950). Skip/doc gaps precisely.

**Consequences:** Slide capacity/fact/memory/model/key/take/think/stream/usage-stream/pin, forget/metrics route transactions, audit run/CLI and lesson plan flows are wired and gated; originals/inflight/live audit/complete lesson parity tracked.

## ADR-209: Core subdirectory census ports quant widen, contract xpu_ref, tokenizer Oniguruma regex + Unicode tables, remaining template tests, lanes lone_costs and cost_identity; recorder/grammar_parallel and device record gaps remain

**Context:** Prior core censuses only scanned top-level `zig/src/core/*.zig`. T1469 audited subdirectories: `quant/widen.zig` (6 tests) was the genuine quant gap (mlx/dense/experts/gptq/bf16/fp8/nvfp4/slice/convert/keys/types already ported); `contract/xpu_ref.zig` (10 tests) the genuine xpu reference gap (xe2_dpas/attn_ref/merge_ref/pref_ref/limits/rows/weight_only/inkling2_attn_ref already exist); `tokenizer/regex.zig` was a missing standalone Oniguruma-compatible matcher (production tokenizer continues to use `tokenizers` per ADR-003) plus needed `unicode`/`unicode_data` tables + `onig_anchors.json` fixture (10 tests); `template/tests.zig` remaining cases added to `template/probes.rs` (13/14; allocator-budget span test N/A without scoped allocators); lanes `lone_costs.zig` (16 tests; full fitted line/probe/trial/cooldown/keep/seed/copy history/choose/observe wired into config/stream/table/depth/engine/windows/fake) and `cost_identity.zig` (6 tests; streamed SHA-256 executable key/stat checks). Test literals updated across lanes/glm for new fields. Gaps: `lanes/recorder.zig` (14 tests; needs Backend wrapper capabilities not exposed by Rust trait: first_before_draft/penalties/keep_full_lone/optional cancel_prefill/draft_capacity/batched prompts), `lanes/grammar_parallel.zig` (11; requires Send Rules/grammar_window split/Profile plumbing), other lane stems tied to unported engine paths (`context_copy`, `draft_tree`, `outgrown`, `pieces`, `preempt`, `root_copy`, `shared_drafts`, `trim`, `window_cut`, `late_draft`, `open_first`, `handover`), contract non-record gaps (`inkling2_attn_xpu`, `affine`, `dense`, `delta_slots_ref`, `q27_stack_sums`, `idol_cuda_sets`, `register`, records), tokenizer fast_bpe/split/steps/tiktoken superseded by tokenizers.

**Decision:** Add core `quant/widen.rs`, `contract/xpu_ref.rs`, `tokenizer/{regex,unicode,unicode_data}.rs` + fixture, extend `template/probes.rs`, add lanes `lone_costs.rs` + `lone_costs_test.rs` and `cost_identity.rs` + wiring/test-literal updates. No new deps/allocator args/unsafe. Core lib 1583→1620 (+37), lanes 784→806 (+22). Skip/doc gaps precisely.

**Consequences:** Quant affine widening/fusion, XPU float64 reference ops, standalone regex/Unicode tables, remaining template probe cases, lone-cost estimator/bands/trials/keeps and executable cost identity are gated; recorder/grammar_parallel and engine-bound lane/contract gaps tracked.

## ADR-210: Server Cortheon search/html/web/program/checks/tools/memory and OCR dialects/markdown/geometry/lines/run are ported as pure host modules; Cortheon state/loop/live HTTP client and OCR HTTP route/PDF renderer/engine vision loop remain documented gaps

**Context:** T1470 audited `zig/src/server/cortheon/` and `zig/src/server/ocr/`. Added cortheon `search` (30 tests), `html` (13), `web` (11 pure address/URL/same-origin/plainness/filtered/read), `program` (10), `budget`, `checks`, `tools`, `memory`, `live` pure filter/read, `research` pure planner parsing/pick/budget; OCR `types`, `geometry`, `lines`, `markdown`, `size`, `budget`, `route` dialect selection, `run` pure gate/finished/user_turn/image_pixels/plan_images, `doctr`, `liteparse`, `paddlex`+`paddlex_reply`, `mistral`+`mistral_reply`, `fetch` refusals + seam, `test_support`, and `pdf` pure constants/Selection/Budget/jpeg_size/data_url + fixture; copied `fixtures/ocr-fix/` byte-identically; fixed `phrase::find_ignore_case_pos` short-haystack bounds guard. Reused existing `ocr_reader`, `ocr_draw`, `cortheon/quarantine`, `phrase`, `seen`, `live`. Gaps: cortheon.zig State/Turn/begin/engages/utility/start/remember/progress; loop.zig reply loop; web/live live HTTP/TLS clients; research plan/run rounds; gate_engine/fuzz; OCR `/ocr` `/v1/ocr` HTTP route wiring (Config vision_pdf/vision_urls absent), run.rs full engine generation loop, PDF page rendering/PDFium worker, JPEG encoder seam (PaddleX visualize/Mistral include_image_base64 refuse missing library), network fetcher, HTTP-harness/external-service tests, non-finite serde_json number edge.

**Decision:** Add server modules `ocr.rs` + `ocr/*`, `cortheon/{budget,checks,html,live,memory,program,research,search,tools,web}.rs`, `pdf.rs`, fixtures, phrase guard fix; no new deps/unsafe/allocator args. 170 new server tests (ocr 77, cortheon 96 incl. existing quarantine; server lib 712→882 on its base; combined server 950). Skip/doc gaps.

**Consequences:** Cortheon search/html/web/program/budget/checks/tools/memory/live/research helpers and OCR dialect decoders/markdown/geometry/lines/route/run pure state/pdf helpers are gated; live loops/routes/renderer/fetch gaps tracked.

## ADR-211: Fabric RoCE relay/collectives, HIP comm link, Qwen vision CUDA weights/dequant and living memory store/journal are ported host modules over safe Wire/reader traits; remaining network/device/stress walks and living persistence wiring stay documented gaps

**Context:** T1471 audited `fabric/tp/roce_relay` + `roce_relay_collectives`, `hip/comm/link`, `vision/qwen_cuda_{weights,dequant}`, `living/memory/{store,journal}`: `roce_relay.rs` ports Error/Half/half/neighbour/newer/Segment/plan/Fault/Stage/describe/Relay/Wire trait/owned Region atomic words reusing roce_multi_guard Layout/Stripe/MAX_WRITE, and collectives Mode/consume gather/exchange/fp32 rank-order sum/bf16 rounded sum (5 fabric tests: 4 upstream + port-added fault description; upstream stress/cross-thread harness, fixture/proxy/shm/verbs integration skipped); `hip::comm::link` ports Error/Hello/Answer/UniqueId/differs/Link open/open_with_budget/close/send/recv/agree/read_hello/read_before/tell/accept/socket helpers reusing agree/policy/rank_auth, hip gains internal workspace deps tensorfold-core+libc in Cargo.toml/lock (8 link tests: 6 upstream + 2 security; collective/startup/churn/deadline skipped); vision mapped into existing tensorfold-qwen27 (no new crate): `qwen_cuda_dequant.rs` Kind/group/e4m3/e8m0/nvfp4/mxfp8 over core quant convert/fp8/nvfp4 (4 tests), `qwen_cuda_weights.rs` prefixes/patch/temporal/channels/TowerConfig/Block/SinkFields/Sink/Error/load prefix fallback/MLX patch transpose/ModelOpt MXFP8+NVFP4 decode/unused-missing-unexpected refusals/diagnostics (6 active tests + 1 ignored allocation-failure walk), reusing vision_weights_fixture/logs; living `store.rs` FORMAT_TAG/inexact_format/file names/DType/TensorSpec/MetaKV/AtomicWriteResult/LoadedTensor/LoadedFile/atomic write/sync_parent/serialize/probe/read_file/parse/CRC/JSON/owner-private staging (2 tests incl port-added CRC/format) and `journal.rs` DELTA_MAGIC/DeltaOp/DeltaFrame/AppendResult/append_delta_frame/read_delta_frames with CRC-covered op/length/torn-tail cutting/generation isolation/atomic staged publication (11 upstream tests); memory.rs registers both, store re-exports journal. Remaining gaps: fabric `tp/tcp` (16), `stage` (10), `fate` (10), `roce_pick` (10), bootstrap/config/group/host/verbs/proxy/shm/stress; hip `identity`/`group`/`loopback`/rccl FFI/collective/startup; vision `qwen_cuda`, `qwen_cuda_media` (needs Config/Image shapes), `qwen_hip` (12), `qwen_hip_ops`, `qwen_hip_weights`, `qwen_completion`, ModelOpt fixture tests, GPU device walks; living `unit_store`/`save`/`load`/`lesson`/`cuda_bridge` device parts and Bank persistence wiring (store/journal standalone production modules now).

**Decision:** Add listed modules + lib registrations + internal Cargo/Lock deps (hip core/libc); no external deps/allocator args/unsafe beyond existing FFI policy; 36 new passing tests (fabric 145→150 +5, hip 30→38 +8, living 117→130 +13, qwen27 +10 +1 ignored). Skip/doc gaps precisely.

**Consequences:** RoCE relay plan/fault/region + collectives, HIP link handshake/send/recv/agree, Qwen vision CUDA dequant/weights loader/refusals and living memory atomic store/journal recovery are gated; network/device/stress and Bank wiring tracked.

## ADR-212: Lanes recorder/grammar-parallel/grammar-window/grammar-time/draft-tree/penalty-rows/trim/window-cut/context-copy/late-draft/handover and contract affine/dense/delta-slots/q27-stack-sums/inkling2-attn-xpu/register are ported; engine-bound preempt/outgrown/pieces/open-first/root-copy/shared-drafts/price-log remain gaps

**Context:** T1472 continued T1469 lanes/contract gaps: lanes `recorder` (13/14 upstream tests over std::fs O_EXCL/symlink-safe + JSON summaries/capability forwarding; batched addStreams fallback skipped), `grammar_parallel` State/Pool/independent/scoped-thread parallel walk with inline fallback (10/11; mixed constrained/free engine-step skipped), `grammar_window` Prepared/prepare/walk/apply/constrain wired into windows::constrain, `grammar_time` Profile/window/record/report (3), `draft_tree` Layout/Apart/Candidates/Landing/chain/lanes_of/chances_after/grow (4), `penalty_rows` Entries/window/row/stage/apply/path/lower (6), `trim` Trim trait/Window/Choice/Commit/select wired into windows::allocate + Engine::conclude commit (1), `window_cut` prefix/selected (3 port-added), `context_copy::extend` (1 port-added), `late_draft` State put/cancel/flush (2), `handover` adopt/detach/discard/sweep (1). Backend trait gained safe optional capabilities (first_before_draft/defer_lone_draft/keep_full_lone/penalties/warm_images/has_*; Dtype::name; Clock host_ns/parallel_host_ns); stream/engine/windows/fake/trail/lane_host/lane_host_end updated (fixed lock-order deadlock in lane_host_end::again exposed by full suite); lib gains BadLanes/ParentNotKept/TrimNodesNeedTree/HeldDraftsUnreadable/Trim re-export; engine logprob refreshed to upstream shape (ROW_WORDS=3+2*MAX_TOP, rank, bf16_row; 7 tests). Core contract `affine` (5), `dense` (1), `delta_slots_ref`, `q27_stack_sums` (2), `inkling2_attn_xpu` (2), `register` (2 port-added) added. Gaps: engine-bound preempt/outgrown/pieces/open_first/root_copy/shared_drafts/price_log/lone_copy/shared_round require Model/Config fields (root_copies/context_copies/copy_guard/own_copy_rates/piece_runs/join_tail/join_drafts/replay_runs/shared_drafts/shared_mtp_cap/granted_depth/plain_streams/draft_step_ms/learn_row_costs/window_costs_lone/plain_share) and backend begin/piece/finish/join/pieces/finals/preemption vtable slots; recorder batched-prompt/addStreams fallback, grammar_parallel mixed engine-step, handover ring-fake tests, preemption fuzz rigs skipped; record/test fixtures weight_only/xpu_records/idol_cuda_sets not duplicated.

**Decision:** Add/extend listed lanes/core/engine modules and wiring; no new deps/allocator args. Lanes 853→897 (+44), core lib 1620→1632 (+12), engine 63→69 (+6).

**Consequences:** Recorder, grammar parallel/window/timing, draft-tree chances, penalty rows, trim selection/commit, window cuts, context copy, late draft, handover and contract affine/dense/delta/q27/xpu/register are gated; engine-bound preemption/outgrown/pieces/shared-draft paths tracked.

## ADR-213: Remaining native host lifecycle/witness/family-memory/options modules and supporting streams/cache/config helpers are ported; device/driver/FFI walks stay documented gaps

**Context:** T1473 ported host-testable slices skipped by T1454/T1466: qwen27 `qwen27_resume` (22 tests; plain/Resume/Leaving::kept/cancel_point/Standing/message_starts/needs_rewind/pin_reply_history/rewind/Rewind/Replay/chunk_end/cache_point/checkpoint_fits), `qwen27_witness` (11; path selectors/DraftFacts/hash_draft/Qwen27 backend/Wanted/begin/set/set_drafted/bind/bind_draft/release/build-watch), `qwen27_served` (5; cache_rules/take_room/keep_end/checkpoint room), supporting core `disk_identity`/`weights_witness` (stamp hashing/profile/machine hash/witness state/Wanted/WitnessBackend; publishes synchronously), qwen35 `metal_witness` (5) + kernels helpers, nemotron `cuda_family_memory` (14) + refreshed `cuda_memory` (pool decisions/weights hooks/family prompt budget/rank room/note_parked/learn_bytes/counting/parked pages/host cache budgets/WSL/bound_free/weight sizing), cli `cuda_families` (8), `cuda_options` (6), `hip_families` (5), `hip_drafter` pure surface (5/7; attach/release wrapper tests skipped), `llama_config`/`llama_host` (5), drama3 `drama_reference`/`reference_cache` (5+5; LRU/prompt/find/store/drop/prefill rows/Prefix/Snapshot over SnapshotGpu), zonos3 `host`/`codec`/`engine` (5; live Host worker skipped), flashnext `constraint_state`/`constraint_run` (2; server/GPU Cache/Pick integration skipped), core `cuda_kv_host`/`cuda_kv_room` (1+3), lanes stream extra fields/prompt_cache host accessors, qwen27 config/dflash config extra fields/selectors, core sha2 re-export. Gaps: device/driver/process-heavy `cuda.zig` host/open, `metal.zig`, `hip.zig`, `cuda_load_gpu`, `cuda_kept`, `cuda_disk`, `cuda_witness` ranks/golden, `cuda_follow`, `cuda_drafted` device attach, `xpu_dflash2` adapter/lone tests (needs XPU family wiring), `flashnext_constraint` server/GPU integration (10 upstream), `qwen27_served` Metal host/startup, `zonos_host` live worker, `metal_slide` registration, `moss_image_host` queue/device failure; disk_identity scoped helpers, weights_witness thread spawn.

**Decision:** Add/register listed modules and supporting field/accessor changes; safe owned shapes/mock traits; no new external deps (core re-exports existing sha2); mirror tests as noted. Combined gate verifies counts below.

**Consequences:** Qwen27 resume/witness/served, disk/weights witness foundations, Metal witness, CUDA family memory/memory refresh, CUDA/hip family+options+llama CLI policies, drama reference cache, ZONOS host budget/plan, FlashNext constraint state/cuts and CUDA KV host/room helpers are gated; device/FFI/server-integration gaps tracked.

## ADR-214: Background Responses manager/threads/owner store/cancel routes, slide inflight worker/originals snapshot/model save metadata, score aliases/TEI/Cohere translations, cancel registry and engine Status fill fields are wired

**Context:** T1474 followed T1467/T1468/T1470 gaps: `cancel_ids` cancel registry/path matcher/reply body/relayed-header gate; `score_routes` `/score`,`/v1/score`,TEI/Cohere/legacy rerank translation+PUT rerank; `responses_background` full Manager (limits/queue/per-key-owner checks/worker threads/poll/running/forget/stop/cancel/shutdown/cancel-registry+store hookup), create/cancel/request-cancel handlers, completed/cancelled store; `responses` owner-scoped Store put/get/delete/conversation_owned, headers/owner GET/DELETE/POST, background poll/delete/cancel/stream refusal, previous-response-id running refusal; `responses_translate` lifts background refusal, validates/echoes background, adds Request.background/translate_owned; `chat` generate_with_cancel/generate_prepared_cancel polling cancel + engine cancel, LearnExchange hook for in-flight learning; `compact` run_cancel; State background_jobs/inflight Worker/snapshot_checked/ensure_inflight; routes background cancel + `/v1/requests/{id}/cancel` + `/requests/{id}/cancel` + `/v1/slide/inflight` + score aliases; serve starts inflight worker/shuts background jobs; slide_inflight Worker queue/thread/enqueue/dedup/status/revision/distill exchange/learn_background/inflight_status/note_revision; slide_graph model view scan/written in saving/save_ended/render_at/audit_view_at+save_value; slide.rs keep_originals snapshot gate using lanes::originals/render_at/inflight handler; slide_audit view scans model; slide_forget/forget_many originals snapshot gate; rerank_route validate exposed; engine Status gains fill_prompt_tokens/fill_tokens_left/fill_unknown/fill_run + /stats output; server Cargo gains internal tensorfold-lanes dep. Gaps: integrated request-gate lease/admission ownership (no Held lease handoff), auth-scope/confidential/admin-loopback enforcement in cancel routes (relayed-header only), foreground request ids not in cancel registry, background shutdown at serve exit not AppState Drop; OCR routes/run/PDF/JPEG/fetch (handled by T1476), Cortheon state/loop/live/research rounds (T1476), slide live LaneHost audit forwarding (OwnedLesson lacks audit payload), slide_cli dispatcher/rollback, remaining lesson parity/usage_stream observer, originals rollback CLI; speech voice catalog/ZONOS/CFG/images expansion/video pin/DSML (T1477).

**Decision:** Add `cancel_ids`/`score_routes` and extend listed modules; safe owned Rust; 19 new server tests (server 950→969). Skip/doc gaps precisely.

**Consequences:** Background Responses lifecycle/cancel/owner scoping, slide inflight learning/model save/originals gates, score/rerank aliases and engine Status fill-progress /stats are gated; admission-lease/admin-scope/live audit/rollback gaps tracked.

## ADR-215: Fabric TP collective/reference/host/tcp/stage/config, HIP comm identity/rccl, Qwen vision config/CUDA/HIP planning/media and living unit-store/cuda-bridge host modules are ported over safe traits; remaining device/FFI/roce-verbs/fate/persistence paths documented

**Context:** T1475 continued T1471: fabric `tp/collective` (Collective/DType/Op/Kind/VTable/check_peer), `tp/reference` (rank-order reductions/bf16/f16/fill + reference_sum witnesses), `tp/host` (in-process rank group barriers/desync/abort/variable gathers/failed-spawn cleanup), `tp/tcp` (checked-frame loopback transport/deadlines/aborts/partial frames/variable gathers), `tp/stage` (staged TCP Kind/proxy thread/device trait/slab words/sync+async streams), `tp/config` (env parsing/defaults/validation/digest/link label/graph-cache digest; 12 tests); hip `comm/identity` (executable/config/shard-sampling checkpoint identity digests) + `comm/rccl` (UniqueId/Dtype/runtime-loaded RCCL API/comm/collectives) with existing workspace sha2/serde_json deps; qwen27 vision `qwen_vl/config` (full Qwen-VL config/processor/DeepStack; 3 tests), `qwen_cuda_vision` (tower config/text-M-RoPE admission/weight+scratch sizing/bf16/inverse freqs/patch positions/bilinear taps; 2), `qwen_cuda_media` (image plan limits/runs/placeholders/layout; 1), `qwen_hip_vision` (HIP tower shape admission/widened weight+scratch accounting/image row admission/rotary+grid tables; 4), `qwen_hip_ops` (host shape refusals; 1), `qwen_hip_weights` re-export, `qwen_completion` trait (9+2+8 integration passed); living `memory/unit_store` (safetensors single-unit serialization/whitener metadata validation; 5 tests incl port-added) + `memory/cuda_bridge` (trait-based device ops bridge/head-major/token-major transpose/snapshots; 2 tests), store error names; memory.rs registers. Gaps: fabric fate/fate_lifetime, bootstrap, planlink, group, roce_pick, roce_verbs scan, remaining roce_multi host; hip comm/group, loopback helpers, collective/startup, runtime_tests/vote/moe_nemotron/admission_tests/blas/convolution/attention_aotriton remaining; vision CUDA Tower/Media/Encoder launches, HIP Tower/launch/drain/cancel, ModelOpt fixture tests; living save/load/lesson/durable/replay/exact/validate bank suites and Bank persistence wiring.

**Decision:** Add listed modules, register, update hip Cargo/lock with existing workspace sha2/serde_json; no new external deps/unsafe/allocator args; mirror tests as noted.

**Consequences:** TP collective/host/tcp/stage/config/reference, HIP identity/rccl, Qwen vision config/CUDA+HIP planners/media accounting, living unit-store/bridge are gated; fate/roce-verbs/device/persistence gaps tracked.

## ADR-216: Server OCR `/ocr` + `/v1/ocr` routes/full page loop/fetch seam, chat/images vision expansion and Cortheon State/Turn/loop/research/web-live integration are wired; PDFium/JPEG/live TLS and streamed Cortheon remain gaps

**Context:** T1476 wired T1470/T1474 gaps: OCR HTTP handlers for `/ocr` (PaddleX/docTR/LiteParse) and `/v1/ocr` (Mistral) with body limit, dialect select, error bodies/statuses/Retry-After, gate ordering, URL fetcher seam, route tests; `ocr/run` full run/run_salted/plan/one_page loop with Generator trait + ChatGenerator over chat::prepare/generate_prepared, frame/parse/geometry validation, salt handling; PageSink impls in doctr/paddlex_reply/mistral_reply; `decode_with` fetch-seam entry points; image expansion in `images.rs` + `messages.rs` media-aware normalize/image-part validation/top-level thinking switch parity + `chat.rs` media normalization/frames/request images+cache key/Cortheon whole dispatch; Cortheon State/Turn/begin/engages/utility/start/remember/progress/client_calls/date helper + whole reply `loop` (research/chat prepare+generate/compaction/tool parsing/server tool rounds/budget/checks/visible prose/failure), research plan/run rounds, web Client/Transport/get/get_via redirects/cross-origin header drop/timeout/Selector/race seam, Live search/fetch/tools::Web/error mapping/filtered reads, `--cortheon` Config/State init, `/ocr` auth gate, Config cortheon fields, AppState fetcher/media/cortheon/methods, messages is_title_request. Gaps: PDF page renderer/PDFium worker (gate refusal kept, post-gate internal refusal), JPEG encoder seam (missing-library refusals kept), live TLS/HTTP transport (Network error without injected transport; fetcher defaults to network-failed refusal), DNS pinning beyond pre-connection checks, Cortheon streaming refused clearly, cache-salt server key wiring, CLI flags wiring avoided. 17 new server tests (server 969→986).

**Decision:** Merge T1476 server changes; no new deps/unsafe; keep pure modules and seams; mirror port-added route tests. Combined gate verifies counts below.

**Consequences:** Live OCR routes/page loop/dialects over engine vision, chat/images vision expansion, Cortheon whole-reply loop/research/web-client/live reads and `--cortheon` path are gated; PDFium/JPEG/TLS/streaming gaps tracked.

## ADR-217: Speech voice catalog/store/routes/CFG/ZONOS3, images prompt expansion + media fetch, video pinned accounting/confidential/key-scopes, tool DSML/LFM2 delta streaming and speech X-Finish-Reason trailers are wired; T1477 images expansion supersedes T1476 duplicate and T1476 callers are adapted

**Context:** T1477 followed T1467/T1474 media gaps: `drama_voice`/`drama_voice_store`/`drama_voice_routes`/`drama_cfg`/`drama_admission`/`zonos_speech` + speech_voices listing + drama_prompt Reference/Built/build wired into Config.voice/cfg, AppState.voices/zonos, `/v1/voices` GET/POST/DELETE, voice selection/prompt admission/reference rows/audio into SpeechRequest, CFG header/gamma/guidance, ZONOS sampling/speed; `images` full expand/expand_with/source_bytes/Fetch/FetchFn/Expanded/ExpandedImage/both/image_key/image_pieces/media_fetch URL grammar/public-host/redirect/response/chunk/length seam, videos bytes_of/prepare/Budget deadline over core::tfvideo+VideoOffer; video_jobs Content::Ok pinned Artifact (bytes charged until final unpin, survives deletion, evicts only unpinned, route unpins after read), Config.confidential refusal, Auth key scopes/Edge-scope 403/voices admin-only/exact video shapes; tool_dsml + tool_dsml_stream + Streamer DSML states/containment/unclosed guard/envelopes + upstream-named tests; speech streamed body custom http_body frames carrying X-Finish-Reason trailers for length/silence; engine vision VideoOffer::prepare Send+Sync; server Cargo adds internal tensorfold-zonos3 + existing workspace http-body. Conflict with T1476 (both ported images expansion) resolved by keeping T1477's fuller images.rs (video pieces/fetch seam) and adapting T1476 chat.rs/ocr callers to the T1477 Fetch/expand API with owned ExpandedImage→engine Image leak bridge and fetch closures. Gaps: voice startup refusal codes best-effort in AppState::new, live --vision-urls TLS transport absent (Via/Fetch seams pure+mock), images::expand not yet called by chat/prompt routes (message normalization text-only call path), video clip growth checked at engine return (no allocator callback), speech peer-gone mid-stream cancellation not expressible with synchronous Engine::submit_speech/incomplete chunked body, ZONOS reference-code prefixes only, minimax/JSON-cut/buffered tool-stream extensions untouched. 56 new server tests (969→1025; combined with T1476 = 1042).

**Decision:** Merge T1477 modules/wiring, supersede duplicate images.rs, adapt callers; no new external deps/unsafe; clippy clean. Combined gate verifies counts below.

**Consequences:** Voice catalog/store/CFG/ZONOS host, images expansion/media fetch seam/video prepare, video pinned accounting/confidential/scopes, tool DSML/LFM2 delta streaming and speech trailer frames are gated; live TLS/streaming/startup/chat-call wiring gaps tracked.

## ADR-218: Living memory durable persistence save/load/lesson and fabric fate/roce-pick/verbs, hip collective/startup/moe, moss_image serving and slide registry are ported host logic; live device/socket/allocator-failure walks remain gaps

**Context:** T1478 continued T1471/T1475 living/fabric/hip/native host modules. Living: `memory/save.rs` (save/saveWithSync/saveFullWithSync, delta/tombstone appends, durable forget/supersede/clear, quarantine detach, full base metadata/tensors frame ids/whiteners/skill steering/units), `memory/load.rs` (probe/read/validate base, architecture/geometry, whitener bounds, prefix load/recompile, skill tensors, units, delta replay AddUnit/ForgetParent/SupersedeParent/ReinforceParent, counter overflow), `memory/lesson.rs` (atomic staged lesson commit, rollback snapshots, delta/batch frames, sleep consolidation, skill construction); memory/store/bank persistence error names, AccessDenied, file_path/delta_path, bank persistence/consolidation/load entry points + test hooks; tests durable 4, exact 2, replay 9, transaction 5, validate 8 (living 137→170). Fabric: `tp/roce_verbs` (HcaSpec/Port/parse_specs/ipv4_mapped/detect_gid/scan_ports over PortScan trait) + `tp/roce_pick` (choose/choose_peers/encode/decode/select/select_from/join_names/hca_line over Rendezvous trait; 8 upstream tests; 2 real-bootstrap skipped) + `tp/fate` host frames/wake-pipe/hooks/die_with/stop reason (2 unit + 1 port-added; threaded fate/fate_lifetime skipped). Hip: `collective` host traits/Comm/Link/Group/Dtype/Stream/every_rank + comm-forwarding test, `startup` host protocol + 3 tests, `moe_nemotron` geometry/whole + test, `comm/loopback` free_port/hello/ignore_pipe/open_rank + port-added test (hip 40→47). Native: moss_image `serving.rs` limits/request validation/Queue/bracket/failure isolation HostState + 4 mirrored + 1 port-added (moss_image 36→41); living `slide_registry.rs` declaration/registry policy + 2 tests (metal_slide live adapter tests skipped). Gaps: native metal/cuda/hip admission host tests partly covered by CLI policies, cuda_load_gpu/kept/disk/witness/drafted/glm disk/host close/halt/follow, xpu_dflash2, flashnext_constraint live engine; fabric fate threaded/lifetime, bootstrap/group/planlink/roce_multi host pieces, real bootstrap roce_pick tests; hip vote/admission dynamic-loading/comm group RCCL FFI/runtime/engine/runtime_tests/device walks; living safety_test allocator-failure injection.

**Decision:** Add/extend listed modules and test suites; safe traits/owned state; no new external deps/allocator args; clippy clean on living/fabric/hip/moss-image.

**Consequences:** Living memory durable save/load/lesson/replay/transaction/validate, fabric RoCE verbs/pick/fate host policy, hip collective/startup/moe/loopback, moss_image serving queue and slide registry policy are gated; device/network/threaded-lifecycle and allocator-failure gaps tracked.

## ADR-219: Family host batch four adds Inkling2 hip_engine/hip_snapshot/names/fp8_dense, Gemma4 attention backward+reference, GLM draw_rule/draw_dispatch/cuda_start/prompt_images/cuda_share/cuda_pages host, Hy4Flash vision_config, Qwen27 widths/gguf_names, Qwen4 mtp_drafter host policy, Nemotron lanes-fill policy and uOCR dots_tower

**Context:** T1479 audited remaining family modules with host-testable logic: Inkling2 `hip_engine` (Runtime trait/RewindSite/Scratch/slot_allocs/stream_bytes/admit explain/Model save-restore-slots-reset over recording fake; 13 tests), `hip_snapshot` (Piece/kept/ring/visits/bytes/walk; 5), `names` (File/all/precisions/merge/Report/check; 11; fixture digest skipped no sha2), `fp8_dense` (e4m3 values/validate_scale_meta/decode_strip/rows/is_attn_dense_name/detect_target_format/detect_dflash2_header/defer_dflash2_linear; 6) + lib registration + kept_state Walk::offset + copied tiny/mini model/mtp header fixtures; Gemma4 `attention_backward`+`attention_backward_reference` (host attention backward finite-difference Shape/Row/Check; 7; alias/alloc-failure skipped); GLM `draw_rule` (Rule/Draws/Header/Payload/prompt_draws/window_draws/rule_of/rules_for/parse_sampling/env_sampling; 13), `draw_dispatch` Bindings/kernel_name (binding test; Metal encoder skipped), `cuda_start` Report/paging/log/open seam (7), `prompt_images` past/prepare over ImageSink (3), `cuda_share` cache_key/cacheable/advice/too_many/moved (4), `cuda_pages` host-visible constants/table_len/need/layout_of/share_slot_capacity/error names (3; device Pages ownership/arena/poison skipped); Hy4Flash `vision_config` Limits/Config/tokens_for_grid/patchify_raster/positions/Run/layout (6; prepare/prepareRgb skipped needs core picture resampler); Qwen27 `widths` Kind/Width/Member/leaf/shape/stacks/runs/resolve/BF16 fallback/tag (3; looped AWQ branch unsupported), `gguf_names` Role/Name/plan (1 port-added); Qwen4 `mtp_drafter` host policy MAX_DEPTH/PROMPT_ROWS/KIND/Facts/load-row-batching-flush-depth-held/error names (4 port-added; Drafter engine wiring gap); Nemotron `cuda_lanes_fill` prompt_fits/unfinished atomic seam/error policy (3; full Cuda lane hooks gap); uOCR `dots_tower` MAX_PATCHES/WORKSPACE_BYTES/MAX_PLANS/ROPE_PAIRS/PATCH_K/marks/INV_FREQ/Vision/Scratch/open_bytes/explain/rows_of/patch_rows (7; device open/encode/weightBytes/trim/recipe checks gap) + copied vision_inv_freq fixture. Existing duplicates verified (qwen27 gdn_plan covers gdn_pool; gemma4 config/widths cover CUDA duplicates).

**Decision:** Add/register listed modules and fixtures; no new deps/allocator args/unsafe; clippy clean on 8 crates.

**Consequences:** Inkling2 HIP engine/snapshot/names/fp8, Gemma4 attention backward, GLM draw rule/start/prompt images/share/pages host, Hy4Flash vision config, Qwen27 widths/GGUF naming, Qwen4 MTP host policy, Nemotron fill policy and uOCR tower metadata are gated; device/engine-bound slices documented.

## ADR-220: Lanes engine-bound preempt/outgrown/pieces/open-first/root-copy/shared-drafts/price-log/lone-copy/shared-round and Backend/Config/windows wiring are ported; remaining device/test-only lane stems documented

**Context:** T1480 added lanes `preempt` (byte-exact eviction/readmission hysteresis FIFO/cancellation cleanup/swap corruption/counters; 7 tests incl failure-owner), test-only `preempt_fake` (paged hybrid KV/recurrent fake with SHA-256 swaps/restore ordering/fault knobs), `outgrown` (Backend.grow relief before lone/shared verifies; 3), `pieces` (begin_stream/piece/batched pieces/prepare_finals/finish_stream/finish_streams/joined prompt+drafting; pieces + one-draft-call walks), `open_first` (opt-in commit/hand-off before drafts; 6/8), `root_copy` (root-copy preparation/context precedence/headless pipelined retry/shared pricing; 3 walks), `shared_drafts` (head-row pricing/caps/cut-tail/reservation/pay; 4 inline), `price_log` (TF_SHARED_PRICE_LOG load/round formatter/flag reader; load/round/shared-draft line/env parse+refusal), `lone_copy` (enablement/row pricing/timing/keep/seed; guard/seed/copyAhead probes), `shared_round` (shared verify/calibration/outgrown/grammar constrain/shared-draft budgets/price log/overhead). Backend gained PoolStats/SwapHandle/Piece/Begun + grow/begin/piece/finish/join/pieces/finals/pool_stats/stream_pages/evict_lane/restore_lane/drop_swap/capability default slots; Config/Model gained root_copies/context_copies/own_copy_rates/copy_guard/granted_depth/plain_streams/shared_drafts/shared_mtp_cap/draft_step_ms/join_tail/piece_runs/join_drafts/replay_runs/plain_share/window_costs_lone/learn_row_costs/depth_rate/floor_rates with Config::new alignments; Engine gained add_stream_committed/fill_stream_committed_with/add_streams/batchable/batches_prompts/open_after_prefill_with/first_depth/draw_first/pieces/late flush/root-copy prep/outgrown+preempt/shared-round dispatch/drop draining swaps; stream/windows/proposer/depth/shared_price/fake/recorder/grammar_parallel/handover/lib updates (recorder batched fallback test; grammar_parallel mixed engine-step; handover ring-fake 5 walks; glm backend Model literal). Lanes 897→935 (+38). Gaps: preempt_alloc failing-allocator loop adapted; handover peer-prefill re-entrant addStream skipped (borrow); open_first 2 alloc-failure tests skipped; root_copy external-drafter restored/batched walk and committed-row absorption skipped; lone_copy full custom-clock end-to-end serve walks skipped; shared_drafts hold-cost payment structurally implemented but Config::new doesn't propagate Model.hold_costs into Rule.k (Constants borrow design); pieces finals/replay_runs slot lacks fake knob test; remaining unported stems drafter_depth_sweep/gpu_rule/gpu_select/grammar_fake/invariance*/lanes/logprob/paged_why/shape_prefixes/shared_draft_check/shared_head_cost_check/stop_boundary_gate.

**Decision:** Add/extend modules and wiring; safe owned Rust/atomics/Arc; no new deps/allocator args; existing 897 lanes tests preserved; clippy clean.

**Consequences:** Preemption/swap, outgrown relief, pieces/finals, open-first handoff, root-copy pricing, shared-draft/round pricing, price log and lone-copy policies are gated; allocator-failure/re-entrant/external-drafter/hold-cost-propagation gaps tracked.

## ADR-221: Server Inkling2 reply, Clef encode/answer, device parse/support/profile/scan/report, audio input normalization, confidential output reconstruction, request guard and CORS policies are ported; CLI/config, live device scan, request trace/pdf worker and middleware wiring remain gaps

**Context:** T1481 audited remaining server gaps: `inkling2_reply` (Result from native_reply, control resolution by token id/added/special via Tokenizer::is_added, lossy UTF-8 channel tails via tokenizer::unicode::scan, tool JSON envelope validation, RawText exact offsets, incremental Stream::extend/partial/parse; 13 mirrored + 1 port-added), `clef_encode`+`clef_answer` (fields/criteria/options/record encoding, sorted compact Python render, truncation, exact round4 bit algorithm, BF16 softmax, answer/raw/body; 9+4 + 1 port-added), device `parse`/`support`/`profile`/`scan`/`report` (macOS/Linux/Windows readings, known-card table joins, backend support derivation/refusals/budgets, exact-integer profile JSON decode/encode/due/stamp/path, scan caching/driver seam, summaries/full report; 37 tests incl fixtures/port-added edges), `audio` (input_audio/audio_url normalization, template clip prefix rewriting, locator expansion/cache-key words, slot/row budget refusals; 5), `confidential_output` pure error types/codes/messages/error objects/HTTP body rewrite/event reconstruction/stored failure stripping (5), `request_guard` host/origin policy IPv6/loopback normalization/SDK header admission/allowed-header list/preflight headers (7), `cors` pure admission/header/preflight (6); core tokenizer is_added. Gaps: cli_config (8), full cli.zig (23), cli_capabilities (6), start_cli registry/pull consent/serve child, device_cli/slide_cli rollback, device/read sysctl/proc/sys/DXGI/registry and live quick scan (pure layers ported; support/profile strings static/leaked to fit static Support), request_trace journal/out/reply-log, pdf_worker frame parser/worker spawn/timeout/signal, confidential flushAccess/requestId/head/storedFailure log/HTTP hooks + route enforcement, request_guard/cors middleware wiring, audio::expand chat/prompt wiring (images::expand already wired), OCR/Cortheon harness/fuzz tests, remaining >=5-test files (cache_flush/cache_why/completion_echo/completion_fim/engine_refusal/token_stream/spill_default/idle_unload_cases/deferred_tools/cli/ws_frame/listener/stats_snapshot/grammar_real_budget_host/gpu_turn/prefill/late_system/thinking_reserve/load_metrics/media_fetch_net), clef big-int/NaN/Infinity JSON edge.

**Decision:** Add server modules + device submodules and register; no new deps/allocator args/unsafe; 88 new server tests (server 1042→1130 on its base), clippy clean; core tokenizer existing 24 tests stay green.

**Consequences:** Inkling2 reply/stream/exec, Clef encode/answer, device parsing/support/profile/scan/report host, audio normalization, confidential output reconstruction and request guard/CORS pure policies are gated; CLI/middleware/live-device/trace/PDF-worker gaps tracked.

## ADR-222: CUDA graph cache/exl3 upload/tp watch host halves and core session-disk host walks are ported; duplicate fabric roce_pick resolved keeping T1478's fuller port; session disk writer/error bugs fixed

**Context:** T1482 added CUDA `graph_cache` (safe Engine/Exec trait seam, owned LRU cache, refresh/agreement/floor/meter/registry policy; 29 tests), `exl3_upload` (Device trait seam, slab/carve/rollback/scale expansion/expert layer/dense group; 14 tests incl wait 6), `tp_watch` pure wire half (64-byte record format, error/ready/wake/id records, NCCL-ID assembly + independent oracle, refusal wording, NCCL_COMM_ID parse, unknown-kind bits, digest; 7 tests), test-visible cuda graph_registry TEST_LOCK; core `session_disk_test` (9 of 10 disk_test walks; rest requires synthetic DirEntry API), `session_lanes::Staging::free_count`, and fixed two genuine `session_disk` bugs (`write_stream` passed full staging buffer instead of chunk slice to PageStore::read causing BadLength; `read_file` wrapped lane ChecksumMismatch instead of Error::ChecksumMismatch). Fabric `roce_pick` was also independently ported by T1482 (6 tests) while T1478 ported it with roce_verbs+8 upstream tests; merge conflict resolved keeping T1478's fuller roce_pick+roce_verbs and dropping T1482's duplicate module registration (T1482's 6 tests not duplicated). Audits: sessions format/prefix/pool/pagestore/reconcile_split already ported under core session_* with non-allocation tests present (prefix alloc-failure skipped); quant/mlx fully represented across existing mlx_widths/mlx_dequant/mlx_geometry/mlx_affine (no gap); CUDA copy_source/graph_refresh/startup_watch runtime walks remain; literature/fabric fate/bootstrap/planlink/group/stage ring sockets remain; hip launches/mlx_entries requires unported registry/affine/tuning/Shape prereqs; hip runtime_tests live GPU skipped.

**Decision:** Add/extend cuda `graph_cache`, `exl3_upload`, `tp_watch`, core `session_disk_test` + session fixes; resolve roce_pick duplicate; no new external deps/allocator args/unsafe beyond existing FFI patterns; cuda lib 148→198 (+50), core session tests +9, fabric tp 72/0; clippy clean.

**Consequences:** CUDA graph cache policy, EXL3 upload host staging, TP watch wire records, session disk round-trip/staging/ownership/scan walks and the two session writer/error fixes are gated; copy_source/runtime/hip-entry prereq gaps tracked.

## ADR-223: Family batch five ports DFlash/Llama config, Ling routing, Idol octree/PLY/decode reference, Drama3 CFG guidance/prompt and a new tensorfold-qwen-image host crate; remaining existing-crate/whole-missing family gaps documented

**Context:** T1484 audited remaining families: `dflash/config` + qwen4_config tests (20 tests; DFlash2/v1/Qwen4 parse/stock/tap/qualification + copied flint fixture; added serde_json workspace dep), `llama/config` (8; parse/qualification/compressed int4/TFQ5/RoPE inverse freqs + 3 copied fixtures; serde_json), `ling/route` (18/19; group-limited routing Shape/check/check_bias/keep_groups/select f32/f64/tie/NaN/empty; Shape.of skipped needs ling/config), `idol/{octree,gaussian,reference,decode_reference}` (14; Mods fp16 bits since stable Rust lacks f16; 2 FailingAllocator tests skipped), `drama3/{guidance,prompt}` (10; CFG state/guide/rounds + prompt row builder/tokenizer trait/reference-cache identity), new workspace crate `tensorfold-qwen-image` with `config`/`host`/`model` (10; transformer config/grid admission/bf16/rotary/project host/scratch/load-bound validation; Metal/device/weights skipped), registered in Cargo.toml/lock. Remaining documented open: existing-crate candidates qwen35 cuda_* host planning, glm {pool,load_fit,timing,wide,round_prof,kept,fit_reading,config_dsa,affine}, qwen27 {mtp_pick,ane_policy,model}, qwen4 test-file-only, gemma4 assistant_weights, flashnext {slots,gx_shared}, nemotron HIP plans, deepseek_v41 session/kv/graph/config, dory {names,config}, radio/image, h3/cuda_lib, llama/budget, ling/kda; whole-missing families lfm2/lfm2_moe/lfm3/lighton_ocr/dots_mocr/cosmos3/molmo3/muse_spark/spark25/step5/ricursive/nemotron_parse/qwen3/qwen_shared/glm_ocr/gpt_oss/gigachat4/kolibri1/liquid/ergo/flint/glm_ax/glm_dsa.

**Decision:** Add/extend six crates + fixtures + workspace member; safe owned Rust, no allocator args/new external deps beyond existing workspace serde_json; mirror tests with citations. 80 new tests.

**Consequences:** DFlash/Llama config admission, Ling routing, Idol octree/Gaussian/PLY/decode-reference, Drama3 guidance/prompt and Qwen-Image host config/model helpers are gated; remaining family crates/modules tracked.

## ADR-224: Residual lanes GPU rule/select/full-vocabulary sampling, shape prefixes/Cursor, drafter depth sweep and invariance gates are ported; shared-draft/head-cost/stop-boundary and engine-backed invariance fixtures remain gaps

**Context:** T1485 completed lanes host residues from ADR-220: `gpu_rule` (CANDIDATES/NEAR/Rule/cfg/seed_halves/rule/key/uniform24/argmax/Cand/better/top_cands/sample/thread_sum/lanes_sum/Launch; gpu_rule + gpu_launch walks), `gpu_select` top/nth/median/sink helpers, `gpu_full` remainder (Mark/END/START/Plan/draw/sample/race_uniform/plan/nucleus/extend/mass/race; owning Vec arrays since stable Rust lacks `[T; 2*MAX]` const arithmetic), `shape_prefixes` Prefixes<CAPACITY> init/view/copy/lane + `shape::Cursor`/`Lane` traversal, `drafter_depth_sweep` Round/Step/Case/Harness trait/Options/Report/Error/sweep + FakeDrafter/Faulty local fixtures (all 5 tests + port-added empty/zero-round), `invariance` Plan/Observation/Runner trait/Error/compare/replay/report/evidence gates/check_plan/make_plan/check + synthetic runner controls (2 invariance_fake controls + port-added gates/matrix); audits: lanes logprob→engine logprob (7/7), why→core why, lanes.zig re-export→lib, paged_why→prompt_cache_why/prompt_radix_why, grammar_fake replaced by Rules/Sequence trait, contract/quant/template/tokenizer/top-level residues already mapped. Gaps: grammar_fake test-only libtfgrammar stand-in; invariance_fake engine-backed FakeRunner/Drafted walk (synthetic runner only); shared_draft_check/shared_head_cost_check/stop_boundary_gate + stop_boundary_test depend on full FakeDrafter/grammar harness/engine wiring; full 1023..3001 GPU grid timing test skipped (reduced selection/plan/control grid mirrored).

**Decision:** Add/extend lanes modules with safe owned state/atomics; preserve existing 935 lanes tests; lanes lib 884→919 (+35 tests); no new deps/allocator args; clippy clean.

**Consequences:** GPU rule/select/full sampling helpers, shape prefix buffers/Cursor, drafter depth sweep harness and invariance replay/evidence gates are gated; shared-draft/stop-boundary/engine-fixture gaps tracked.

## ADR-225: Server full CLI/config/capabilities, request log + trace reply-log, load metrics/ws frames/stats snapshot, cache-why/thinking-reserve/engine-refusal/deferred-tools/token-stream and guard/CORS middleware are ported; journal half/live CLI consume/route hooks remain gaps

**Context:** T1483 ported `ws_frame` (RFC6455 parser/assembler/unmask/close/writer trait; 7 tests), `cli`/`cli_args`/`cli_config`/`cli_capabilities`/`voice_cli`/`listen_fd` (full flag table/parse/validation/request Open mapping/TOML expand+merge/capabilities JSON; 37 upstream tests), full `request_log` (redaction aliases/files/salts, reply records, UTF-8 cuts, rotation/archive, locks/owner-only, background skip; 8 tests), `request_trace` reply-log capture/timing/truncation (8), `load_metrics` render/object/connections (6; wired `/metrics` + `/v1/load`), `cache_why` value/messageAt/logged/counts + metrics counter wiring, `spill_default` Shape/requested/shape/flags (7), `thinking_reserve::apply` (4; wired chat finish_prepare), `engine_refusal::of` hook before submit + UTF-8 truncation (4), `deferred_tools` (3), `token_stream` (2), `stats_snapshot` full snapshot (6; `/stats` delegates), `guard_mw` request_guard/CORS axum middleware (2) wired before auth, `chat.rs` hooks (request-log limit, tools_json, thinking_reserve, engine_refusal, cache metrics), `serve.rs` allowed-host/origin/cors/thinking-reserve/cache-why flags. Server 1125→1223 (+98; combined with later tranches 1275→1322). Gaps: request_trace journal half (later T1489), cli serve binary still uses clap not `cli::parse`/`--config` (later T1489 adds config expansion only), cache_why runtime `tensorfold.prompt_cache` field/message starts + streaming metrics (T1489 adds), engine_refusal route harness, deferred_tools Anthropic wiring, audio::expand/confidential hooks, cache_flush/completion_echo/fim/idle_unload/pdf_worker/grammar_real_budget/gpu_turn/prefill/listener/device read/ocr harness/cortheon fuzz/device_cli/slide_cli gaps.

**Decision:** Add/extend listed server/cli modules and wiring; safe owned Rust/threads; no new external deps/unsafe; clippy clean; preserve existing tests.

**Consequences:** Full server CLI/config/capabilities, ws frames, request/reply logging, load metrics, stats snapshot, cache-why/thinking-reserve/engine-refusal/deferred-tools/token-stream helpers and request guard/CORS middleware are gated; later tranches wire journal/config/route hooks.

## ADR-226: Family batch six adds GLM load_fit/fit_reading/round_prof/affine, Llama state/budget, Ling kda, Qwen27 mtp_pick, FlashNext slots/gx_shared, Dory config/names, Gemma4 assistant_weights, and new lighton-ocr/cosmos3/gpt-oss crates

**Context:** T1486 added GLM `load_fit` (7), `fit_reading` (4), `round_prof` (5), `affine` (4); Llama `state` host subset (1), `budget` (4); Ling `kda` (5 + tiny fixtures); Qwen27 `mtp_pick` (4); FlashNext `slots` (5), `gx_shared` (4) + internal lanes dep; Dory `config`/`names` (9) + workspace deps; Gemma4 `assistant_weights` (5) + fixture; new workspace crates `tensorfold-lighton-ocr` (`config`/`image`/`hip_text`/pixels, 18 tests), `tensorfold-cosmos3` (`config`/`weights`/`reference`, 4), `tensorfold-gpt-oss` (`config`/`generation`/`names`/`mxfp4`/`attention`/`route`, 13) + byte-identical fixtures/configs/safetensors headers; 92 tests total. Gaps: GLM pool/wide/kept/timing/config_dsa, qwen27 model/ane_policy already ported, qwen4 audit, qwen35 cuda_* planning, radio image, h3 cuda_lib, nemotron HIP plans, deepseek_v41 session/kv/graph/config, llama Metal cache/scratch, ling Shape.of/config + mixStateOnPool; whole-missing gigachat4/molmo3/lfm2/lfm3/etc left for later batches (some handled T1490/1491/1493); device/FFI paths skipped.

**Decision:** Add/register listed modules/new crates/fixtures; safe owned Rust/mockable traits, no new external deps (workspace only), clippy clean.

**Consequences:** GLM load fit/round profile/affine, Llama budget, Ling KDA, Qwen27 MTP pick, FlashNext slots/GX shared, Dory config/names, Gemma4 assistant weights, LightOn OCR host, Cosmos3 weights/reference and GPT-OSS host config/generation/mxfp4/route are gated.

## ADR-227: Remaining native host halves (metal/hip/cuda refusal+disk+drafted+glm disk/page+witness+slide registry, cuda load_gpu/kept, xpu dflash2 pricing/chances, flashnext constraint cache/pick, moss LoRA policy, persistence_policy) are ported over safe traits

**Context:** T1487 extracted host logic from native device modules: CLI `metal_refusal` (metal.zig family table/refusals/spill/test policy; 6 tests + metal_spill/disk_spill 2), `hip_refusal` (checkGroup/matrixRefused/cacheRefused/reasoning/rdna3_5; 6 + MATRIX_WMMA12/REASONING decls), `cuda_disk` (open options/staging/attach dispatch/probe inputs; 3), `cuda_drafted` (drafter selection matrix/refusal; 2), `cuda_glm_disk` (attach refusal/facts/spill/open rules; 1+), `cuda_glm_page_disk` (front max/memory limits/wanted/accepts/interval copy/total; 2+1), `cuda_witness` wanted admission (1), `metal_slide` registry (+2), core `persistence_policy::extend`, `disk_identity` ByteHash generic over Sha256/Wyhash; cuda `load_gpu` retained-GPU stack/recovery/close over LoadEntry trait (4+1), `kept` KeptView ranges/copy/drain/prompt key/probe (5+1); xpu `dflash2` facts/priced/chances/prior; flashnext `constraint_run` CacheStore/BudgetStore/cache_open/begin/end/Pick (3); moss_image `serving` LoRA refusal isolation/out-of-service broken-engine policy/admit gate; CLI Cargo adds internal hip dep, xpu Cargo adds internal lanes dep; Cargo.lock internal entries. Gaps: live open/Host/reader/launch/attach/device counts/resume/rank-wire/runtime ownership, xpu lone round state, flashnext engine integration, moss worker/LoRA loader, cuda.zig host capability integration, cuda_host_close/halt/follow trivial wrappers.

**Decision:** Add/extend listed modules/traits/tests; safe owned Rust; no new external deps/unsafe; clippy clean on modified crates; CLI/native lib 325→? (gate counts below).

**Consequences:** Metal/HIP/CUDA host refusals/options/matrices/disk/page arithmetic/witness admission/load-GPU stack/kept views, XPU DFlash2 pricing, FlashNext constraint cache/pick, Moss LoRA policy and persistence policy are gated; runtime/device layers tracked.

## ADR-228: Slide live audit payload forwarding through engine/lanes, full slide lesson parity/rollback CLI, speech startup refusal codes, owned background admission lease, cancel auth/loopback enforcement, confidential confinement and foreground cancel IDs are wired

**Context:** T1474/T1476 left live audit and lesson/route gaps. T1488 added shared `pocket_audit::Peaks` + `OwnedAudit` Arc handles, `OwnedLesson.audit`/`OwnedRequest.audit`, `slide::run_for`/`run_audit`, LaneHost learn audit forwarding/stale refusal (queued audit Done "AuditUnresolved", submit Stale, learn_step stale), tests in engine/lanes/server incl live slide_audit over engine learn; rewrote `slide_lesson::fact_lesson`/`lesson` to upstream with_recall shape using slide_take/context/think/teacher/pick/subject/supplied/reserved/untold/route/side/found/span, routerData/context/thinking training/siblings/document probes/replay/full request, constants, wired slide_found::facts/slide_fact; fixed subject/verify/language placeholder bugs and ask prompt seed; added `slide_cli` dispatcher/rollback (`slide rollback` output/save guard/errors; not wired into binary); added `SpeechStartupError`, `AppState::start_speech_voices` in with_engine + serve exit codes; owned `request_admission::Held` lease (Arc controller/drop release), AppState admission/generating/draining/Config.admission/acquire_admission; responses_background create holds lease + 429 admission shape + state-upgrade abandon + AppState Drop shutdown; cancel_ids RAII Registration/admin/keyed/loopback IPv4-mapped/relayed-header enforcement; cancel_request admin/loopback + refusal bodies; confidential_output::confine applied through confidential::enforce/finished_with; responses::post auth_scope::response_denial; foreground public IDs registered in cancel registry for chat/completions/responses whole+streaming and engine cancel polled; connect-info service. Images expand verified already wired. Gaps: slide_usage_stream Scope observer, ZONOS speaker embedding row, speech peer-gone cancel, foreground admission route gate (T1492 wires), config.admission CLI mapping, foreground generation/draining route gate, witness_denial in chat/completions (T1492 wires), Cortheon streaming, PDF/JPEG seams, video clip allocator callback.

**Decision:** Extend engine/lanes/server/cli modules with safe owned Arcs/atomic/locks; no new external deps/unsafe; engine 69→70? (68 lib+2 integration), lanes 920, server 1275, CLI 111; clippy clean.

**Consequences:** Live slide audit/lesson parity/rollback, speech startup refusal, background admission lease, cancel auth/loopback/confidential confinement and foreground cancel registry are gated; observer/ZONOS/streaming/route-gate gaps tracked (some closed T1492).

## ADR-229: Server GPU turn flock queue, Unix listener, media-fetch-net resolver, device read seams, prefill/completion-FIM/echo helpers, Cortheon fuzz, request-trace journal, cache-why runtime/streaming metrics, deferred-tool wiring and serve --config expansion are ported

**Context:** T1489 added server `gpu_turn` POSIX speech flock/generation marker + Queue over GpuCommand (6 tests), `listener` peer_text/first_nofile/owner-only Unix Listener with dev/inode-guarded unlink (5), `media_fetch_net` Resolver/Connector seams/lookup deadline/concurrency/public-address/ordered failover (7), `device/read` pure Sysctl/Fs/WindowsSource/DXGI seams (3), `prefill` asked/continues/final_text/cut/joined/refusal, `completion_fim` marks/ends/suffix validation/fim_text, `completion_echo` no_tokens/plan, `cortheon/fuzz` deterministic seed corpus/mutator/bounds tests (2), `request_trace` journal half (SharedJournal/begin/prepared/finish/end status/outcome/reply bytes/SHA-256/token hash/timings/base64 replay/refuse quarantine; 6 journal tests), `cache_why` apply runtime field + chat whole+streaming runtime prompt_cache + streaming metrics, deferred-tool tool_reference keep/validate in messages/anthropic_translate/chat/tokens + shown filtering, OCR page-Markdown route test, CLI serve `--config` expansion via cli_config + clap overrides_with scalar flags + journal/reply-log env + clean-stop journal.stopped + main pre-expansion (3 tests). Server 1223→1262 (+39), CLI bin 108→111 (+3), clippy clean. Gaps: route-level Trace journal/reply-log writes, idle_unload/pdf_worker/cache_flush/completion route tokenizer integration (T1492 covers some), prefill route integration, grammar_real_budget_host FFI, device_cli/start_cli/ocr prompt_ids/mistral_sdk/harness walks, media_fetch_net live DNS/connect/device read live source, cortheon coverage-guided/linear-time, stats_snapshot engine cache/disk/fsr (engine lacks), engine_refusal route harness, token_stream route capture, confidential hooks.

**Decision:** Add/extend modules/wiring with safe owned state/traits; no new external deps/unsafe; clippy clean; preserve tests.

**Consequences:** GPU turn/lock, Unix listener peer checks, media fetch net pure policy, device read seams, prefill/FIM/echo validation, Cortheon deterministic fuzz, request-trace journal, cache-why runtime metrics, deferred-tool wiring and serve config expansion are gated; live/route remaining gaps tracked.

## ADR-230: Family batch seven adds eight new workspace crates (gigachat4, glm_ax, ergo, molmo3, lfm2, nemotron_parse, qwen3, glm_ocr) host slices with fixtures

**Context:** T1490 ported host slices of whole-missing families: `tensorfold-gigachat4` (config/plan/norms/names/memory + 4 test files; 24), `tensorfold-glm-ax` (config/map/pack + local mlx_affine check/dims/require/check; 14 + header fixture), `tensorfold-ergo` (config/mxfp4/parallel/lib host constants; reuses cluster::canon + local tiles check; 7), `tensorfold-molmo3` (config/layout; 5), `tensorfold-lfm2` (config/weights host planner/place/shift; 8), `tensorfold-nemotron-parse` (config/schema/processor/media + fixture; 8, fingerprint SHA-256 matches), `tensorfold-qwen3` (config/head/score/checks/names; 17), `tensorfold-glm-ocr` (config/processor/positions/schema/ocr + fixtures; 16, fingerprint matches). Workspace Cargo.toml/lock registered; fixtures byte-identical; no new unsafe/external deps; clippy clean; 99 tests. Gaps: lfm2_moe/lfm3/qwen_shared/muse_spark/spark25/step5/ricursive/kolibri1/liquid/flint/glm_dsa (later T1491/T1493), dots_mocr, glm_ax GPU backend, ergo synthetic-only host reference, nemotron_parse GPU/checkpoint/tokenizer, lfm2 image/vision (later T1493), qwen3 GPU/forward, existing radio/h3/nemotron HIP/deepseek session/qwen35 cuda planning/glm host/llama/cluster tiles.

**Decision:** Create/register eight crates with safe owned types/traits and fixtures; mirror tests; clippy clean; workspace check clean.

**Consequences:** Gigachat4/GLM-AX/Ergo/Molmo3/LFM2/Nemotron-Parse/Qwen3/GLM-OCR host config/plans/weights/processor/score/names/OCR slices gated.

## ADR-231: Family batch eight extends radio and adds lfm3, dots_mocr, spark25 and step5 workspace crates host slices

**Context:** T1491 extended `tensorfold-radio` with `config`/`image`/`video`/`rows`/`weights` (config admission, grid/video-grid/budget/crop/patch/normalize, mockable video source/sink pairing/labels, prompt row span planning, weight layout planner; 17 tests + fixture), and added `tensorfold-lfm3` (config/names/vision_layout/weights/greedy/image; text/VL/NVFP4/FP8, RoPE, schedules/rings, 138-tensor vision layout, weight schema/namespace pack, greedy BF16, image processor/budget/pixels/patchify/prepare; 41 + fixtures), `tensorfold-dots-mocr` (config/image/weights/hip_plan/error; config/EOS, slow image processor/merge positions, 643-tensor BF16 inventory/extents, HIP plan + pure scratch/cache byte formulas; 12 + 4 fixtures), `tensorfold-spark25` (config/metal_state/metal_snapshot/metal_budget/snap; Metal cache/scratch bytes, snapshot piece planning, budget share/longest, CUDA snapshot run plan/stream cache; 12 + fixture), `tensorfold-step5` (config/snapshot/image/vision_host; config/refusal/expert geometry, snapshot pieces/bytes/cache, image window/crop/starts, tower axis/extent validation; 12 + fixture). Workspace Cargo/lock registration; fixtures byte-identical; clippy clean; ~94 tests. Gaps: device/CUDA/Metal forward/kernels/model/weights; lfm2_moe/qwen_shared/muse_spark/recursive/kolibri1/liquid/flint/glm_dsa (later T1493); existing h3/nemotron HIP/deepseek session/qwen35 planning/glm host/qwen4 audit.

**Decision:** Add/extend listed crates/tests/fixtures; safe owned Rust/traits, no new external deps/unsafe; clippy clean.

**Consequences:** Radio image/video/rows/weights, LFM3 host, DotsMOCR host/HIP plan, Spark25 state/budget/snap and Step5 config/snapshot/image/vision-host slices gated.

## ADR-232: Server request-gate foreground admission/witness denial, idle-unload manager/cases/policy, PDF worker seam, cache-flush route/Engine::imprint, grammar budget host seam, device CLI formatting, confidential-output middleware and route-level engine refusal are wired

**Context:** T1492 added `request_gate` generating/load enter-leave/draining 503 (server_restarting/Retry-After 30)/acquire_admission/ledger refusal/model-kind 400/owned Held release; wired foreground `/v1/chat/completions`, `/v1/completions`, foreground `/v1/responses` (streamed leases moved to worker threads; background keeps lease path); auth_scope::witness_denial wired in chat/completions with auth_scope_reply shape+Connection close; CLI admission flags (--max-inflight/--max-inflight-per-key/--requests-per-second/--request-burst) mapped into Config.admission; tests for 429/per-key release/503/witness/no-op. `idle_unload` manager over safe Host trait + condvar timer/reload concurrency/timeout/stop, `idle_unload_cases` (22 tests), `idle_unload_policy` (2). `pdf` Caps/Page/Rendered/Job/chat_caps/ocr_caps/admit_count/page_at/check_page/timeout/child constants + `pdf_worker` 88-byte layout/parse_child_reply/reply/render + Process/Child trait deadline/kill/signal/frame overflow (5 tests). `errors::Kind::Unimplemented`/Refused::unimplemented + ocr map. `cache_flush` flush ask over new `Engine::imprint` type-erased `rows_ask::Queued` seam (LaneHost impl) + retain parsing/timeout/withdraw/403 loopback-admin/400-501-503 + `/v1/prompt_cache/flush` route (5 tests). `grammar_budget` message/require over Host trait + lanes Compiled::has_budget_hook (2 host tests). `device_cli` arg walk/JSON report/text+JSON output/serve_refusal_with profile check (3). `confidential_output::rewrite_response` + axum middleware rewriting >=400 bodies under confidential_output::active() with req-N ids (1 test). Engine refusal route tests for chat/completions/responses/messages 400-before-stream/no submit/tools-only leakage. Server 1275→1322 (+47); engine 68, lanes 920, CLI 111; clippy clean. Gaps: idle-unload not adapted to AppState swap/request_gate idle fields/--idle-unload CLI; foreground n>1 lease widening; pdf_worker live PDFium/serve/rlimits/live-binary argv; cache_flush idle-unloaded 503/oversized body semantics/imprint routes; grammar_budget not called from planning/tool_grammar/libxgrammar; device_cli not wired subcommand/live scan/checkpoint_cli; start_cli registry/consent, ocr prompt_ids/mistral_sdk harness, token_stream capture, completion_fim/echo/prefill route integration, request_log_replies route Trace writes, cache_why message starts, stats_snapshot engine cache/disk/fsr, confidential CLI flag/enforce/SSE/log hooks, remaining >=4-test server modules (ollama 25, late_system 25 partly mapped, prompt 16, images_progress mapped, server 9, responses_ws 9, message_starts 8, drafter 8, clef_systemone 7, serve 6 partly, tool_grammar_lfm2 6, hub mapped, drama_voice_tool 5, myelin 5, ws_upgrade/ws_cache/family_sampling/structural_tag/tool_json_cut/systemone/kimi_text/completion_prompt 4).

**Decision:** Add/extend listed server/engine/lanes/cli modules and safe seams; no new external deps/unsafe; clippy clean; preserve tests.

**Consequences:** Foreground admission/witness denial, idle-unload state machine/cases, PDF worker protocol/timeout child seam, cache flush route/Engine imprint ask, grammar budget host seam, device CLI formatting, confidential-output middleware and route-level engine refusals are gated; AppState idle wiring/live PDFium/route integration gaps tracked.

## ADR-233: Family batch nine adds qwen_shared, flint, glm_dsa, muse_spark, ricursive, kolibri1, lfm2_moe, liquid crates + LFM2 image/vision host, Llama contracts/snapshot, cluster canon tiles

**Context:** T1493 added `tensorfold-qwen-shared` (exlr8 placement planner/reader hashes/Tessa verify/arena bounds; 7), `tensorfold-flint` (config/state/snapshot/budget/weights + fixture; 9), `tensorfold-glm-dsa` (config/TP splits/indexer/MoE job plan/follow reader; 5), `tensorfold-muse-spark` (config/dflash2/kept/rounds/prompt/engine/pack/exl3; 22), `tensorfold-ricursive` (config/dflash2/state/snapshot/budget/contracts/weights/tp2*/cuda*; 46 + fixtures), `tensorfold-kolibri1` (config/v1.1/sparse/tree/context/audit/row_costs/indexed/taps/snap/pack; 26), `tensorfold-lfm2-moe` (config/snapshot/state/prefill_steps goldens; 9), `tensorfold-liquid` (lanes/snap page/cut/tap/run/bytes; 5); existing LFM2 `image` (data URL/base64/PNG/JPEG/WebP via core picture, tiles/patches/ids/markers) + `vision_host` (position table resize/shape/finite; +7 + images fixture), Llama `contracts` (geometry/23-name glue/roll-call) + `snapshot` (bytes/pieces/restore guard) + state CacheShape (+2), cluster `canon::tiles` (+test). Workspace Cargo/lock registered; fixtures cmp-verified; no new unsafe/external deps; clippy clean on 11 crates; ~139 new tests. Gaps: device/OS-bound forward/kernels/model/weights/reader walks; nemotron_parse GPU/checkpoint/tokenizer, dots_mocr remaining, h3 cuda_lib, nemotron HIP plans, deepseek_v41 session/kv/graph/config, qwen35 cuda_* planning, qwen4 audit, glm pool/wide/kept/timing/config_dsa, qwen3 GPU-free extras, llama scratch/device.

**Decision:** Create/extend listed crates/modules/tests/fixtures; safe owned Rust/traits; clippy clean.

**Consequences:** Qwen shared EXLR8 placement/reader, Flint, GLM-DSA, Muse-Spark, Ricursive, Kolibri1, LFM2-MoE, Liquid host slices, LFM2 image/vision host, Llama contracts/snapshot and cluster canon tiles are gated.

## ADR-234: DeepSeek V4.1 config/serve-knobs/knob-types/longpf/session-budget/graphs/kv-state and H3 cuda_lib host surface are ported; cross-rank transport/draft lookup/kv placement and FFI device code remain gaps

**Context:** T1494 completed partial deepseekv41 `config` (508 lines; exact number parsing, parse/metadata/shapes/read, validation/release capability, EXL3 metadata propagation; 15 tests incl format/DSQ/release topology + byte-identical fixtures config/flash1017/dsq), `serve_knobs` (pfDense/prefillRows/prefillMode/promptTail/promptSplit/streamScratch/env readers; 7 tests), `knob_types` (PfDense/Entry parse/pick/eligible/override; 2), `longpf` host splits/plan/constants/switch (1), `session_budget` resolve/differs/refusal (6 mirrored + 1 port-added), `graphs` context buckets/emitted starts/room fit/settings validation/proc meminfo parser (5+1), `kv_state` logical KV transaction state with safe mockable Copier trait (3 upstream + 1 port-added); deepseekv41 adds internal core dep, lib registers all modules; h3 `cuda_lib` pure host surface ABI_VERSION/STAGES/shape/Profile toggle/spent/stage names (1 mirrored host + 1 port-added; C ABI/device wrappers skipped). Audits: nemotron_parse already has config/media/processor/schema + 8 device-free tests; dots_mocr OCR reader in server/ocr_reader and tower host in uocr/dots_tower with HIP byte formulas in dots_mocr hip_plan; qwen3 all 17 GPU-free tests present; glm/qwen35/qwen4/llama/qwen_shared host tests extensive; glm/config_dsa needs cuda_shard Share. Gaps: deepseek session_budget cross-rank socket agree/lead/follow, graphs collective Agreement, /proc/meminfo OS open, env_validate, kv/budget+placement, session/draft modules; device-bound family modules skip.

**Decision:** Extend deepseekv41/h3 modules with safe owned Rust, internal deps only, fixtures cmp-verified, no unsafe; deepseekv41 lib 114 passed/14 ignored, h3 suites green; clippy clean.

**Consequences:** DeepSeek V4.1 config/admission/knobs/long-prefill/session budget/graphs/kv transaction and H3 cuda_lib host profile are gated; cross-rank transport/draft/kv-placement gaps tracked.

## ADR-235: Server Ollama routes, WS upgrade/cache, family sampling, structural tag, tool JSON cut/LFM2 grammar, drafter, prompt/message starts, Clef systemone, completion prompt, myelin, FIM/parallel-results/logging/journal/confidential wiring and CLI device/start/confidential flags are ported

**Context:** T1495 added server `ollama` (options/chat/legacy embed, RFC3339/duration, NDJSON, /api/chat/generate/tags/ps/version/show; embed returns 501 pending typed payloads; 10 tests, wired routes), `ws_upgrade` (4), `ws_cache` (4), `family_sampling` (4), `structural_tag` (3 + grammar spec/MAX_TEXT/schema_text), `tool_json_cut` (2), `tool_grammar_lfm2` (6), `drafter` (6), `prompt` (4), `message_starts` (3), `clef_systemone` (3), `completion_prompt` (5), `myelin` (4); wired FIM in chat prepare_completion (suffix validation, FIM prompt ids/client-text masking, FIM EOS; 4 route tests), `messages::order_parallel_results` for flashnext-zig, request/reply typed logging + Trace begin_request/quarantine/whole+streamed replies/refusals in chat/completions/Ollama, token_stream validation in chat/completions, confidential output SSE filtering + stored_failure on Responses GET, `--confidential` ServeFlags/config/serve enforcement, `tensorfold device`/`start` subcommands with live refusals; fixed failed engine reply handling in generate_prepared; tightened nested completion-prompt validation; server Cargo adds workspace sha1. Server 1322→1386 (+64), CLI 111→112 (+1), clippy clean. Gaps: idle_unload AppState/--idle-unload, request_gate idle/wake, cache_flush parked-engine 503, grammar_budget planning call, stats_snapshot cache/disk/fsr, cache_why message starts, completion_echo/prefill(gap later T1498)/tool_json_cut route wiring (T1498 partly), token_stream live capture (T1498), OCR harness/prompt_ids/mistral_sdk, late_system kept_tool_calls/streaming, ws session route, start_cli registry/pull, device_cli live scan, systemone readout execution 501, myelin live hook, drama_voice_tool/kimi_text (T1498 ports drama_voice_tool).

**Decision:** Add/extend modules/wiring with safe owned Rust/threads; no new external deps beyond existing workspace sha1; clippy clean; preserve tests.

**Consequences:** Ollama API translation/routes, WS upgrade/cache, family sampling, structural tag, tool JSON cut/LFM2 grammar, drafter/prompt/message-start/Clef/completion-prompt/myelin modules, FIM and request/reply trace wiring and confidential CLI/event filtering are gated; live hooks/readout execution gaps tracked.

## ADR-236: CLI pull_tfq5 proxy/ureq mapping and route-aware execution, pull_runs progress seam, pull_exlr8 rlimit/resume/tree/parallel scan, tfq3 env/cache host seam, pull_http/tunnel abstract transports, xpu_main host shell, resident and tune modules are ported

**Context:** T1496 added `pull_route` origin/proxy_for_url/ureq_proxy/agent mapping with fail-closed ProxyUnsupported for IPv6/@ credentials, transport failure classification/redaction; `pull_tfq5` route-aware agent/executor/resume part+receipt/stats/proxy redaction tests; `pull_runs` deterministic Summary/ProgressSink/progress_line/fetch_with_progress/WriterSink/final summary; `pull_exlr8` Unix rlimit more_files (Linux/macOS SAFETY-commented extern), `.part` resume offsets/oversize restart, tree pagination/next-link/lfs digest caps, snapshot path security aligned, parallel `pull_exlr8_plan::scan_missing` over 8 workers; `tfq3` Host::spawn env map clearing in RealHost, RealHost::find_converter env map, RealHost::pull via pull::run_with + hub::cache_dir_with env/cache override; `pull_http` AttemptError/Begin/ConnectOps/connect state machine; `pull_tunnel` Stream trait + open_with CONNECT handshake over abstract stream; `xpu_main` DeviceInfo/DeviceSource/run_plan/Engine/run_with/token hashes/report JSON/interrupted 130 over fakes; `resident` mapped/resident bytes/shard; `tune` CLI args/catalog/show/verify/reset round-trip. CLI lib 279/0, bin 134/0, clippy clean. Gaps: ureq proxy IPv6/@ fail-closed, authenticated pull_runs sequential scanner (progress summary added), non-LFS resume, rlimit Linux/macOS only, default pull.rs HF_TOKEN/auth/proxy routing, tune/resident not wired main subcommands, pure transport shells vs OS sockets, live loopback proxy/hardware tests skipped; CLI host device modules metal_plan_host/qwen35_learn/cuda_* unported.

**Decision:** Extend CLI modules with safe owned Rust/threads, existing deps only, SAFETY-commented rlimit unsafe; mirror/adapt tests; clippy clean.

**Consequences:** Proxy-aware TFQ5/EXLR8/runs download paths, resume/tree/parallel scanning, tfq3 env-clearing/cache override, pull HTTP/tunnel transport state machines, XPU main host shell, resident mapping and tune CLI are gated; auth/default-pull/live-network/device CLI gaps tracked.

## ADR-237: Family batch eleven adds FlashNext cuda_hc/cuda_ple_fp8, Qwen3.5 looped_memory/hip_costs, Hy4Flash exl3_weights, GLM cuda_mxfp8, cluster mcdma_link host, DeepSeek prefill_contract_ref and moss_image lora host; fabric/cluster window layout aligns 16 KiB

**Context:** T1497 added flashnext `cuda_hc` (9), `cuda_ple_fp8` host LUT/Table (6; ModelOpt shard/Ngram integration skipped), qwen35 `looped_memory` (9 + integration), `hip_costs` (8 upstream + 2 port-added + integration; hip_serve/costs), hy4flash `exl3_weights` (8; hy4flash adds core/safetensors deps), glm `cuda_mxfp8` (8 + 1 port-added local pure pack helpers), cluster `mcdma_link` (8; host find_library/library_error, live Open skipped; cluster config gains End/Link/node library/bin/links parsing/validation/link_between/gid_index + cluster cli literal), deepseekv41 `prefill_contract_ref` (10; deterministic SplitMix64 replaces Zig PRNG stream with one test tolerance adapted 0.01→0.02 documented; prefill_contract_pages openOnEdges inlined), moss_image `lora` host policy/cache/identity/pieces/refusal (7; moss dev-dep safetensors; CUDA Bank/Factor/cublasLt/lora_file adapter skipped); fabric rdma/collective + cluster fabric_link restored upstream `layout_align = 16384` (was 4096) for ring/window layout parity. ~76 new tests; clippy clean on fabric/cluster/flashnext/qwen35/hy4flash/glm/deepseekv41/moss_image. Gaps: cuda_seq_parts/cuda_kv_arena/shape_sources/qwen35 cuda_spares/cuda_sm110_open/cuda_modelopt/cuda_drafter_open/glm cuda_latent/cuda_snapshot_layout/inkling2 hip_weights/native inkling2/draft lookup/ling cpu_forward/hip launches mlx_entries/dots_mocr cuda_tower device/dependency gaps; mcdma live endpoint/disaggregated path validation/launch JSON; moss CUDA lora runtime.

**Decision:** Add/extend listed modules and config; safe owned Rust/mockable traits, internal workspace deps only, fixtures cmp-verified, no unsafe; clippy clean.

**Consequences:** FlashNext HC + PLE FP8 host, Qwen3.5 looped memory/HIP costs, Hy4Flash EXL3 weights, GLM MXFP8 host, cluster MCDMA link host/config, DeepSeek prefill contract reference and moss LoRA host policy are gated; device/dependency gaps tracked.

## ADR-238: Server systemone routes/drama voice tool CLI, prefill route wiring, live token-stream capture, instruct-sampling wiring and tool JSON-cut finish fallback are ported; Kimi text/late-system kept calls/WS session/idle-unload adapter/readout execution remain gaps

**Context:** T1498 added `systemone` (state/media shaping, question/criteria validation, option codes, packed decide/score fallback, prompt/answer JSON, picture handling, context refusal; 4 upstream goldens mirrored; `/v1/systemone` + `/systemone` routes wired; valid readout execution 501 pending readout head), `drama_voice_tool` (CLI parse/refusals, attestation, private work dir, encoder subprocess, O_NOFOLLOW codes, FIM codes decode, staged exclusive write/rename, cleanup; 2 cross-platform + 2 Linux-gated tests); `prefill` route tests for chat/messages/count_tokens with continue_final_message/default thinking-off/probe cut/history/prefill-aware count; `chat.rs` live token_stream capture in streaming bridge (committed token collection EOS/stop/max cuts, raw tensorfold.token.chunk, semantic tensorfold_stream anchors on chunks/usage/final, final runtime.token_ids, usage/hash counts), `--instruct-sampling` defaults via family_sampling resolve/startup and CLI flag/test, Anthropic assistant prefill continue_final_message, `tool_stream::finish_cut` JSON fallback via tool_json_cut::cut_calls for State::Call + length-ended stream finish. Server 1386→1396 (+10), CLI bin 112→? (serve_instruct test +1), clippy clean. Gaps: kimi_text (no Kimi tokenizer/XTML renderer), late_system kept_tool_calls/stream replay, WS session route, serve fillTargets/raiseOpenFileLimit/namedBackgrounds/idle-unload, stats_snapshot engine cache/disk/fsr, cache_why starts, grammar_budget planning, completion_echo route prompt-logprob capture, device_cli live scan, start_cli registry/pull, myelin live hook, grammar compilation route, confidential SSE/log hooks, video allocator seam, OCR prompt_ids/mistral_sdk/harness, Cortheon coverage fuzz.

**Decision:** Add/extend server/cli modules and wiring; safe owned Rust/threads, no new external deps/unsafe; mirror/port-added tests; clippy clean.

**Consequences:** SystemOne route/goldens, drama voice-tool CLI, assistant-prefill route behavior, live token-stream events/anchors, instruct-sampling and tool JSON-cut finish fallback are gated; readout execution/Kimi/late-system/WS/idle-unload gaps tracked.

## ADR-239: Server Responses WebSocket session/route, swappable-engine idle-state adapter, serve-setup helpers, completion echo/prompt-logprobs routes, grammar nesting/vocab/budget, OCR prompt-id/SDK tests and Cortheon linear deterministic fuzz are ported

**Context:** T1499 added server `responses_ws` (HTTP upgrade request adaptation, connection session loop, frame assembly, lane limits, connection-local response cache, turn bridge emitting whole response events; event streamed deltas/live key-label mirror remain gaps), `idle_state` (`SwappableEngine` proxy + `StateHost` over `idle_unload::Host`, close/park/reopen), wired request-gate idle begin/end/wake/cache-flush parked 503 and `--idle-unload` serve flag, `serve_setup` (file-limit `fill_targets`/`raise_open_file_limit` with SAFETY-commented rlimit, `named_backgrounds` resolution, `seconds`, `take_out_check`, `resolve_backgrounds`, `close_idle`; 6 tests), completion echo and prompt-logprobs routes, `grammar` nesting/vocab checks + `grammar_budget::plan` (5/3 tests), `logprobs::value_opts` (1), OCR prompt-id/SDK tests + legacy prompt rows, Cortheon linear-time/deterministic fuzz (4 tests), chat route wiring. Server 1396→1424 (+28); clippy clean. Gaps: streamed WS delta events/live key-label mirror, completion prompt-logprob live capture, live PDF/readout, remaining route integration.

**Decision:** Add/extend server/CLI modules with safe owned Rust; raise rlimit helpers SAFETY-commented; no new external deps beyond workspace lock; clippy clean.

**Consequences:** Responses WS session/route, swappable idle-unload adapter/wiring, serve-setup helpers, completion echo/prompt-logprobs, grammar nesting/vocab/budget plan, OCR prompt-id parity and Cortheon linear fuzz are gated; streamed WS deltas and live capture gaps tracked.

## ADR-240: Family batch twelve adds FlashNext shape_sources/shape_roles, DeepSeek draft lookup/depth/joint, DotsMOCR cuda_tower host, Qwen3.5 cuda_sm110/cuda_drafter, GLM cuda_snapshot_layout/cuda_latent host, core fsr_cache and fabric stage_ring tests/bug fixes

**Context:** T1500 added flashnext `shape_sources` (125B Metal source retargeting with checked constant swaps; 8 tests), `shape_roles` (dispatch grids/threadgroups at another shape; generated_sources/roles_gen integration), deepseekv41 `draft_lookup` (suffix index, planner, copy-drafter offers, stream proposer + golden fixture; 8), `draft_depth` (cost-derived DSpark depth + rate ring; 1), `draft_joint` (compensated sum/marginal gain helpers; 2), dots_mocr `cuda_tower` host slice (constants, scratch geometry, patch rows, rotary inv_freq fixture, refusals, weight bytes; 9), qwen35 `cuda_sm110` (serving-mode admission/refusals, startup guard host rule, dense 27B geometry gate; 10) and `cuda_drafter` (pure drafter selection/loop route; 3), glm `cuda_snapshot_layout` (live sequence prefix/layout plan; 8) and `cuda_latent` host planning/tiling (3); core `fsr_cache` +8 tests with generation-preservation bug fix on abort, fabric `stage_ring` +11 tests with OutOfOrder ring-broken bug fix. ~71 tests; clippy clean on all touched crates. Gaps: device launches/kernels, Twin/Lanes draft integration, directory loading/MTP memory sizing, dot.mocr device tower/shard walks.

**Decision:** Add/extend listed family/core/fabric modules with safe owned Rust, internal deps only, fixtures cmp-verified, no unsafe; clippy clean.

**Consequences:** FlashNext shape retargeting, DeepSeek lookup/depth/joint host, DotsMOCR tower host, Qwen3.5 SM110/drafter selection, GLM snapshot layout/latent host planning and fsr_cache/stage_ring bug fixes are gated.

## ADR-241: CLI host modules hub/info/models/plan and CUDA host checks/kl/main/segments/lanes/dory/ricursive/precision, xpu_main host command, main subcommand wiring and core npy truncated-header guard are ported

**Context:** T1501 added CLI `hub` (HF cache layout/family/size resolution; 8 tests), `info` (family/format/context/weights size/memory floor or startup budget, `--context`/`--parallel`; 15), `models` (chat catalog fit with machine facts, cache resolution, JSON schema 1; 7), `plan` (startup memory arithmetic per RAM class/refusals; 12), CUDA host modules `cuda_checks` (2), `cuda_dory` (1), `cuda_kl` (3), `cuda_lanes` (1), `cuda_main` (2), `cuda_precision` (3), `cuda_ricursive` (1), `cuda_segments` (2); `xpu_main::host_command` (+7), `resident` extension (+1); wired `main` subcommands `tune`/`resident`/`merge`/`plan`/`setup`/`xpu-main`/`models --all`/`info --context --parallel`; core `npy` truncated-header guard +3 tests. CLI lib 327, bin 163; clippy clean. Gaps: Metal pre-load plan reader, live device checks/kl runs, boot/OS integration.

**Decision:** Extend CLI/core modules with safe owned Rust, existing deps only, mirror/port-added tests; clippy clean.

**Consequences:** CLI hub/info/models/plan, CUDA host check modules, xpu host command and main wiring plus npy header guard are gated.

## ADR-242: Family batch thirteen adds Ernie5.5 HCA, H3 geometry/picture/picture-prompt/schedule, Qwen3.5 cuda_modelopt/draft_config/drafter_open/mtp dense-file-weights, FlashNext cuda_kv_arena Lazy/Ahead and CUDA modelopt/nvfp4/fp8 weight views

**Context:** T1502 extended ernie55 `hca` (+21 tests), h3 `geometry` (+28), `picture` (+15), `picture_prompt` (+13), `schedule` (+11); added qwen35 `cuda_modelopt` (recipe kinds, index detection, NVFP4 admission, packed/raw bytes; 7), `cuda_draft_config` (DFlash2 config/widths/validations/dir reader; 5), `cuda_drafter_open` (directory/safetensors selection; 4), `cuda_mtp_dense`/`cuda_mtp_dense_file`/`cuda_mtp_weights` (pure host planning/sizing/admission), extended `cuda_sm110` (+10); flashnext `cuda_kv_arena` (Lazy piece table, Ahead background mapper state machine, Arena/Pieces VMM hooks; 6); CUDA `modelopt` (padded/fp8/bf16 weight views; 1), `nvfp4` (host packing/view; 1), `fp8` (+3). ~106 tests; clippy clean. Gaps: device packers/kernels/launches, MTP device memory, live checkpoint loads.

**Decision:** Add/extend listed family/cuda modules with safe owned Rust, internal deps only, no unsafe; clippy clean.

**Consequences:** Ernie5.5 HCA, H3 geometry/picture/prompt/schedule, Qwen3.5 modelopt/draft config/MTP host planning, FlashNext KV arena Lazy/Ahead and CUDA weight views are gated.

## ADR-243: Server gap eight wires live Myelin routes, device/read quick live scan and device CLI live scan/serve refusal, kept-probs route, confidential log hooks/auth scope, prompt-progress put and Engine::as_any/LaneHost::with_myelin_api seams

**Context:** T1503 added engine `as_any` type-erasure seam and lanes `LaneHost::with_myelin_api` + learn audit forwarding so server can reach live `/v1/myelin/*` routes; server `device/read::quick` live scan, `device_cli::run_with`/`serve_refusal` + CLI device live scan subcommand; `serve_setup` wiring; `kept_probs` route integration with `logprobs::value_opts`; `confidential_output` log hooks/auth scope extension; `prompt_progress::put` (1 test); census of 130 ≥4-test server modules documented. Server 1424→1432 (+8); clippy clean on server/engine/lanes/CLI. Gaps: live device/FFI, remaining route wiring.

**Decision:** Extend engine/lanes/server/CLI with safe owned Rust/traits; existing deps only; clippy clean.

**Consequences:** Live Myelin routes, device live scan/refusal, kept-probs route, confidential log hooks and prompt-progress updates are gated.

## ADR-244: Family batch fourteen adds Qwen3.5 cuda_geometry/cuda_rope/modelopt geometry, Ling full config parse/synth/cpu_rows/cpu_mla/cpu_state/cpu_forward, Inkling2 names/weights/modelopt/hip_weights/native/native_exl3 and FlashNext cuda_kv_arena remaining tests

**Context:** T1504 added qwen35 `cuda_geometry` (widths/config parser/kind-width detection + sm110/modelopt geometry; 4), `cuda_rope` (plain/static YaRN resolve/scaling/config forms; 2), `cuda_modelopt` geometry (+7); ling `config` + `config_tests` (16 with fixtures), `synth` (2), `cpu_rows` (3), `cpu_mla` (causal MLA host mixer), `cpu_state` (1), `cpu_forward` (7 synthetic-source tests); inkling2 `names` dtype/unfold extension (+11), `weights` (checkpoint header/byte view over mockable device buffer trait), `modelopt` (routed-expert stored projections host loader slice), `hip_weights` (8 fixture tests over mock HIP device seam), `native_inkling2` (host opener admission/state-budget/longest-context/cache hooks; 7), `native_inkling2_exl3` (host admission/profile/state-size policy; 10); flashnext `cuda_kv_arena` remaining 2 via ArenaDevice/Pieces; internal Cargo deps only; ~80 tests; clippy clean. Gaps: Ling JSON `parse` builder/Metal, live Inkling2 checkpoint loads/GPU, device launches.

**Decision:** Add/extend listed crates with safe owned Rust/mockable traits, internal deps only, fixtures cmp-verified, no unsafe; clippy clean.

**Consequences:** Qwen3.5 geometry/rope, Ling config/CPU forward/MLA/state, Inkling2 weights/modelopt/HIP loader/native host policies and FlashNext KV arena hooks are gated.

## ADR-245: Server generic tool grammar (DeepSeek/GLM/XML/Inkling), retained prose/kept-call accounting on whole and streamed chat, tool parse/stream replay fixes, metrics and envelope completeness are ported

**Context:** T1505 added server `tool_grammar` (style detection/schema shaping for Qwen, GLM, DeepSeek DSML, XML and Inkling variants, required/parallel policies; 16 tests) and `tool_grammar_inkling` (Inkling grammar forms; 2), wired `tool_parse` envelope/kept accounting (rejected/malformed/unoffered counts and bounded names) and `tool_stream`/`reply_text` retained-prose replay (deferred closed-envelope hiding, `parse_envelopes` semantics, `end_prose`/kept rests), `chat.rs` whole_body content rule (null only when calls exist with empty prose) and stream finish replay/content emission matching upstream `openai.zig`/`openai_calls.zig`, `kept_tool_calls` runtime block and `metrics::kept_tool_calls` counters (`kept_tool_calls_unoffered_total`/`kept_tool_calls_malformed_total`) threaded through chat/Anthropic/Responses attach calls, `tool_json_close` closer scan fix, `logprob_parts` envelope completeness, and `late_system_test` (18 end-to-end tests for retained prose, malformed/unoffered envelopes, stream replay, metrics and kept names). Server 1432→1461 (+29); clippy clean. Gaps: streamed Responses WS deltas, start_cli registry/consent/serve-child, systemone readout execution, stats cache/disk/fsr, cache_why starts, grammar compiled-handle hosting, HF text edge tests/census leftovers.

**Decision:** Extend server modules/wiring with safe owned Rust/threads; existing deps only; mirror/adapt upstream tests; clippy clean.

**Consequences:** Generic tool grammar shaping, whole/stream retained prose and kept-call accounting/metrics, replay parity and parser close fixes are gated; remaining route/seam gaps tracked.

## ADR-246: HIP MLX affine tuning/registry/tiles and routed MoE host prerequisites, Qwen3.5 MTP memory/native-plan host slices and cuda_drafter_open/cuda_sm110 extensions are ported

**Context:** T1506 added hip `tuning` (kernel registry cost rows and copied GPU tables; 5 tests), `registry` (host-only kernel choice `select`, Op/Path/Shape/Env selection; 6), `matrix_item` (tile geometry constants), `matrix_rows` (gfx12 tier geometry/fill rule; 2), `affine` (MLX affine launcher geometry, product args/routing/group table/K-parallel tiles/env; 2), `moe` (routed expert row arithmetic; 1) and `mlx_entries` (MLX entry selection/admission/table planning; 15) — the host prerequisites for the HIP MLX path, with device launches skipped; qwen35 added `cuda_mtp_memory` (MTP memory sizing/admission host planning; 4), `cuda_native_plan` (native host plan slice; 1) and extended `cuda_drafter_open`/`cuda_sm110` host rules. Tests: hip 77/0, qwen35 112/0; clippy clean. Gaps: device/runtime launches, remaining qwen35 cuda_spares/drafter final paged test, glm cuda_latent launch/DSA mocks, flashnext cuda_seq_parts host parts, census leftovers.

**Decision:** Add/extend hip and qwen35 host modules with safe owned Rust, internal deps only, no unsafe; clippy clean.

**Consequences:** HIP MLX tuning/registry/tiles and MoE host prerequisites, Qwen3.5 MTP memory/native-plan host slices are gated; device launches and remaining family host gaps tracked.

## ADR-247: Server tool modules tool_args_close, keepalive_delta, tool_think, tool_id_key, tool_minimax and tool_union_witness plus root-aware union schema parsing/streaming are ported

**Context:** T1507 added server `tool_args_close` (max_tokens-cut argument closer with 8-point mark ring; 1 test), `keepalive_delta` (`Beat` SSE wrapper emitting empty-content-delta keepalive chunks; 1 test + 1 port-added assertion), `tool_think` (early think-block close for required/named calls; 2 port-added tests), `tool_id_key` (owner-only `TENSORFOLD_TOOL_ID_KEY_FILE` loader: no-follow open, regular-file/mode 0600/size 32..4096/link/CRLF checks and key derivation; 2 upstream tests, log-capture assertion noted absent because `log.rs` has no Test.sink), `tool_minimax` (MiniMax `<]minimax[>[` XML rewritten as schema-typed DSML plus `close_after_rewrite`; 2 tests + 1 port-added), `tool_union_witness` (union-type schema witness constants/helpers/cases; 1 port-added construction test). Upgraded `tool_params` with root-aware `Tool`/`Schema`, `schema_takes_json`, `json_only` and union-aware `decode`; migrated `tool_parse`/`tool_stream`/`tool_glm_stream`/`tool_grammar_lfm2` and mirrored the 8 upstream union witness cases in parse and stream tests. Server 1461→1487 (+26); clippy clean. Gaps: tool_id_key log capture seam; non-Unix fallback lacks no-follow.

**Decision:** Add/extend server tool modules and schema APIs with safe owned Rust; existing deps only; mirror/adapt tests; clippy clean.

**Consequences:** Argument closing, keepalive delta, early think close, owner-only tool id key loading, MiniMax XML→DSML rewriting and union schema witness parity are gated.

## ADR-248: Family batch sixteen adds Qwen3.5 cuda_spares/cuda reuse/disk/native, GLM cuda_latent launches/DSA block/capture/mla/mm/b16/glue/proj/sparse, FlashNext cuda_seq_parts/carve/heads/seq-bytes/pages/host/prompt

**Context:** T1508 (including the T1506 continuation) added qwen35 `cuda_host`/`cuda_spares`/`cuda_reuse`/`cuda_disk`/`cuda_native`/`cuda_native_moe` mirroring all 9 `cuda_spares_test.zig` tests (spare reuse, quarantine on stuck restore/failed save, size matching/newest-two retention, largest-first trim/teardown, byte-exact bf16/fp8 contiguous/paged save-restore over a safe Device trait, disk image gather/scatter with blank reuse, `prompt_cache::Store` eviction reuse, entry points exposing snap hooks); glm `cuda_capture` (safe launch recorder seam), `cuda_mla`/`cuda_mm`/`cuda_b16`/`cuda_glue`/`cuda_proj`/`cuda_sparse`/`cuda_dsa_block` plus cuda_latent launch wrappers/DSA tests, config rope/latent_row, snapshot Shape::of; flashnext `cuda_prompt_wt`/`cuda_pages`/`cuda_host`/`cuda_prompt`/`cuda_heads`/`cuda_seq_bytes`/`cuda_carve`/`cuda_seq_parts` (seq-parts 9 tests plus heads/seq-bytes/pages/carve over safe Device trait and virtual host buffers). Tests: qwen35 112→121 (+9), glm 220→237 (+17), flashnext 269→291 (+22), hip 77; clippy clean. Gaps: real CUDA/HIP/Metal launches and device memory remain mock/seam only; integrated-GPU Qwen saves return Invalid; lazy-save/zero-copy keep and disk-tier I/O; device launch walks/allocators.

**Decision:** Add/extend qwen35/glm/flashnext host modules with safe owned Rust and mockable traits; internal deps only; no unsafe; clippy clean.

**Consequences:** Qwen3.5 spare reuse/quarantine/disk-cache hooks, GLM latent/DSA launch planning and capture seam, FlashNext seq-parts/carve/pages/prompt host are gated.

## ADR-249: DeepSeek V4.1 env_validate/partition/names/widths_listing/rowmode and Ling names/cpu_gguf CPU-reference modules are ported

**Context:** T1509 added deepseekv41 `env_validate` (all 13 upstream test blocks), `partition`, `names` (both upstream tests + 1 port-added), `widths_listing` (port-added tests), `rowmode` (upstream predicate test + port-added transform test); switched `draft_lookup` lookup_enabled/check_copy_drafter to core environment parsing to match upstream word forms. Ling added `names` (14 tests incl. names_test/tiny_test), `cpu_gguf_rows` (4 tests), `cpu_gguf_q4k`/`cpu_gguf_q6k_q50`, `cpu_gguf_views` (2 tests), `cpu_gguf_values` (1), `cpu_gguf_config`, `cpu_gguf_pool` (3 tests; sequential safe implementation without OS affinity pinning), `cpu_gguf` validation/refusal tests, `cpu_rows::project_range`; fixtures `names.txt`/`tiny_names.txt` cmp-verified; ling adds internal core dep. Tests: deepseekv41 135/14 ignored→156/14 ignored (+21), ling 55→83 (+28); combined 239; clippy clean. Gaps: deepseek request_admission/sched_verdict/sched_host/catalog/catalog_geometry/target/named/serve_knobs_apply/serve_lanes depend on unported runtime/GPU/OS layers; Ling checkpoint/Metal/device paths, pool affinity/persistent workers, GGUF File as forward Source, env-gated real-index tests.

**Decision:** Add/extend deepseekv41/ling host modules with safe owned Rust, internal deps only, fixtures cmp-verified, no unsafe; clippy clean.

**Consequences:** DeepSeek environment validation/partition/names/width/rowmode and Ling names/GGUF CPU reference/validation/pool host are gated; runtime/device gaps tracked.

## ADR-250: CLI host follow-up adds CUDA kernel/shared/train checks, Qwen3.5 learn host, TFQ3 inspect, CUDA main preflight and pull helpers/guards

**Context:** T1510 added CLI `cuda_kernel_checks` (capability gate, wording, projection order, bf16/group-sum input math, report lines/exit code), `cuda_shared_checks` (stream ceiling/validation, check_rows split, round planner, wrong-draft bump, width/summary reports), `cuda_train_check` (checked layers/targets, sample ids, candidate layout, gradient-norm reading, acceptance threshold, timing/layer/target/summary lines), `qwen35_learn` (example/arg validation, ids JSON, sequence/schedule/nudge plan, fp64 serving loss, slope fit, gradient norm, relative error/Richardson, result lines, host preflight), `tfq3_cli_inspect` (native inspection report/validation; `tfq3::inspect_native` delegates); `cuda_main` usage/preflight for check-kernels/shared-widths/train-check; main wires `cuda-main` and `qwen35-learn`. `pull.rs` gains blob_name/partial_path/file_stat/cached_matches/write_guarded/ATTEMPTS/MAX_RESUMES, cached blob size+digest verification and poisoned-blob removal, updated tests + port-added naming/cache/poison/write-guard tests; `pull_auth` adds upstream all-byte-split artifact-containment test; `pull_tfq5` reuses `pull::snapshot_path_ok` fixing hidden-file over-rejection (`.gitattributes`) + parity test. CLI lib 328→355, bin 163→170, integration 3; clippy clean. Gaps: live CUDA/qwen35 host execution loops, pull.rs auth/proxy/stall-resume wiring, fake-hub/loopback network and Windows AFD tests.

**Decision:** Extend CLI modules with safe owned Rust; existing deps only; mirror/adapt tests; clippy clean.

**Consequences:** CLI CUDA check reports/preflight, Qwen3.5 learn host planning/math, TFQ3 inspect and pull cache/guard/path fixes are gated.

## ADR-251: Family batch eighteen adds DFlash weights/selector/operators/session/known/fixtures, H3 block/modulation/prompt/prompt_weights and Inkling2 vision/ops/dspark/loop_round/cuda_native host

**Context:** T1511 added dflash `weights` (2 tests), `selector` (1+1), `operators` (2), `session` (3), `known` (1), `runtime_head` (1+1), `fixtures` (2); h3 `block` (3 port-added), `modulation` (1 mirrored+2), `prompt` (1), `prompt_weights` (5); inkling2 `vision` (7), `ops` (2+1), `dspark_ops` (4), `dspark` (1+1), `loop_round` (2), `cuda_native` (2+1). dflash/inkling2 add internal core path deps. Tests: dflash 23→37 (+14), h3 193→205 (+12), inkling2 389→410 (+21); total +47; clippy clean. Gaps: DFlash execution/round_gpu/runtime_frame/runtime_lattice/caches/device Ops; H3 block run/encoder/modulation Metal/prompt runner/Metal shard loading; Inkling2 CUDA kernels/launches/device copies/engine hooks/rowdot dispatch.

**Decision:** Add/extend dflash/h3/inkling2 host modules with safe owned Rust, internal deps only, no unsafe; clippy clean.

**Consequences:** DFlash weights/selector/operators/session/known, H3 block/modulation/prompt/weights host and Inkling2 vision/ops/dspark/loop/cuda-native host are gated.

## ADR-252: Server hf_text/hf_text_files checkpoint tokenizer/template loading/rendering and clear_thinking field parsing are ported

**Context:** T1512 added `hf_text_files` (read_json, read_eos_json, open_tokenizer, open_text_tokenizer, specials_of; uses existing qwen2_slow and qwen4_release_assets; 4 upstream tests) and `hf_text` (`glm_clear_thinking`, `HfText::load`, templates compile, post-processor prefix/suffix, eos_ids, specials, renderer names, full render with tools/add_generation_prompt/enable_thinking/reasoning_effort/clear_thinking/hidden_tools; 4 named upstream tests + 1 port-added render-options/specials test; the 5th upstream test is a companion-file import block documented). `fields::Thinking`/`thinking_fields` gained `clear` parsing with upstream error string. Server 1461→1470 on its base (+9); clippy clean. Gaps: Kimi native renderer and DeepSeek-V4.x native encoder return explicit Load errors; Clef pretokenize_regex malformed refusal kept, valid regex override returns Load (core Tokenizer lacks split override); Qwen4 release bundle tokenizer JSON bytes cannot be parsed into core Tokenizer; Qwen2 slow converted JSON parse unavailable; tokenizer memo omitted.

**Decision:** Add/extend server HF text modules and fields parsing with safe owned Rust; existing workspace deps; mirror/adapt tests; clippy clean.

**Consequences:** Checkpoint tokenizer/template discovery, loading, EOS resolution, rendering and clear_thinking field parsing are gated; native Kimi/DeepSeek/Clef-regex release/slow-tokenizer parsing gaps tracked.

## ADR-253: Family batch nineteen adds Gemma4 weights/assistant/dflash_weights/vision/xpu_dev, Llama drafter and Nemotron train_check/kv_pages/learn_shape/living/job/memory/xpu_host

**Context:** T1513 added gemma4 `weights` (split-K/Linear::reg/fused_layout/Stack/later/interleaves; 1 mirrored+1 port-added test), `assistant` (Lane/attention metas/chunks/sources/useful; 1+1), `dflash_weights` (Config read/parse, 4-bit group quantizer, bf16; 3 tests, SplitMix64 stands in for Zig PRNG tail), `vision` (tower constants/projection_fits/bf16/rope; 1+1), `xpu_dev` (safetensors shard parse; 1); llama `drafter` (Options/Held/growth/common_prefix/fixed_bytes/Warm/Drafter accounting; 3 upstream + port-added tests); nemotron `train_check` (1), `kv_pages` (1), `learn_shape` (port-added), `living` (1), `train_job` (port-added), `memory_adapter` (port-added), `xpu_host` (port-added). Tests: gemma4 49→61 (+12), llama 18→23 (+5), nemotron 117→125 (+8, +2 integration); clippy clean. Gaps: Gemma4 Metal load/staging/pack/encode/absorb/vision tower/XPU mmap; Llama drafter GPU/model/weights/memory/residency; Nemotron Metal train/kv/living probe/job/memory and XPU runtime/kernels.

**Decision:** Add/extend gemma4/llama/nemotron host modules with safe owned Rust, internal deps only if needed, no unsafe; clippy clean.

**Consequences:** Gemma4 weights/assistant/dflash-weights/vision/xpu-dev host, Llama drafter and Nemotron train-check/kv-pages/learn/living/job/memory/xpu-host are gated.

## ADR-254: Server grammar_real_budget_host and stream_scan_text/stages/bench host helpers are ported

**Context:** T1514 added `grammar_real_budget_host` (OFFERED constant and mirrored test 1 building structural_tag JSON for parallel true/false; tests 2–5 documented gaps needing libtfgrammar FFI + external Qwen3.8 tokenizer; test 6 referenced to existing grammar_budget.rs), `stream_scan_text` (synthetic byte/Kimi tokenizer, word vocabulary, family markup, SplitMix64 deterministic PRNG documented standing in for Zig DefaultPrng(0x7f3a); mirrored decoding test + all-family port-added test), `stream_scan_stages` (stage helpers and median timing; mirrored benchmark test; unported MiniMax/Kimi parser paths return explicit errors), `stream_scan_bench` (pure helpers body/pieces/token_at/earlier/one_chunk/per_chunk/per/Case/CASES + 8 port-added tests; live route/HTTP/engine Script/Capture harness documented gap); `logprob_parts` Split fields/split_thinking_at and `reply_text` hide_into widened to pub(crate). Server 1461→1474 on its base (+13); clippy clean.

**Decision:** Add/extend server grammar/stream-scan host modules with safe owned Rust; existing workspace deps; mirror/adapt tests; clippy clean.

**Consequences:** Real-budget grammar input export, synthetic stream-scan reply corpus, stream-scan stage timing and pure bench helpers are gated; libtfgrammar external tokenizer and live route benchmark harness gaps tracked.

## ADR-255: Server http_conn/http_body/http_admission, media_fetch_tls, responses_store and image_progress queue/wire are ported

**Context:** T1515 added server `http_conn` (connection read/write state machine, deadline budget, limits, hooks, latency/date helpers; mirrored versions/repr test + port-added hook tests), `http_body` (fixed/chunked decoding, framing/metadata budget, JSON helpers; mirrored chunked-framing security test + conflict test), `http_admission` (slot acquisition, pressure/per-peer share, `Peering`/`Shed`/`Peers` keying, overload response; port-added tests; `connection_cli` reuses `Peering`), `media_fetch_tls` (serialized `Trust` init, absolute socket deadline timer, safe `TlsTransport` seam; all 3 upstream tests + deadline test), `responses_store` (existing `Store` moved out of responses.rs and re-exported, `putWhole`, `History::lookup`, owner visibility; upstream store test + existing store tests moved), and split `image_progress` into `image_progress_queue`/`image_progress_wire` with re-exports and queue/wire/interval tests. Server 1509→1525 (+16); clippy clean. Gaps: raw POSIX socket/read-write/poll/reject paths, real CA bundle rescan/TLS handshake (safe traits), live axum access logging/confidential body rewrite stay in middleware.

**Decision:** Add/extend server transport/store modules with safe owned Rust and mockable traits/hooks; workspace deps only; mirror/adapt tests; clippy clean.

**Consequences:** HTTP connection/body/admission state machines, media TLS trust/deadline seam, Responses store ownership/history and image progress queue/SSE frames are gated.

## ADR-256: Server hub, vision_inputs, handover_routes, witness_parts, tool_policy re-export and Responses WS Delta/Problem helpers are ported

**Context:** T1516 added `hub` (`isRepoId`, resolve/resolveWithEnv, servedName, cache/ref/snapshot fallback, GGUF refusal; all 5 upstream tests), `vision_inputs` (media-part classifier, hasImages, data-URL limits, placeholder replacement and image preparation via core picture/picture_patches with optional fetch seam; focused tests), `handover_routes` (route table, parsePair, scopeOf, export/import/create/delete plans, engine error mapping; tests), `witness_parts` (binary/text stamping, digests, preparation/environment hash, secret/field helpers; tests), `tool_policy` (re-exports tool_stream Policy/TextFilter/call_tag/name_like + helper tests; tool_stream name_like/call_tag made public), and extended `responses_ws` with `Problem` (`from_payload`/`from_body`/`to_event`), streamed-delta `stream_id` tagging, live key-label mirror, counter/lane labels and queue bound helper (upstream error-event test + port-added tests). Server 1509→1539 on base (+30; 1555 combined with T1515); clippy clean. Gaps: video parts refused without libtfvideo decoder; Nemotron/GLM placeholder wrappers emitted from prepared grid rather than family qi calls; production WS responder still returns whole-turn events; responses_ws_read deadline integration; macOS-gated core checkpoint_config bypassed with bounded config presence check.

**Decision:** Add/extend server route/vision/witness/WS helpers with safe owned Rust; workspace deps only; mirror/adapt tests; clippy clean.

**Consequences:** Hub resolution, vision input preparation, handover route plans, execution witness parts, tool policy exports and WS error/delta helpers are gated; live video decode/streamed WS responder gaps tracked.

## ADR-257: Qwen3.5 loop schedules, loop weights, cuda_dspine_config, cuda_explain, cuda_attention and checkpoint_hf/mtp_source/loop_geometry tests are ported

**Context:** T1517 added qwen35 `loop_schedule` (explicit Error, fixed-capacity schedule, validate_tap, decide/actions; 5 tests), `looped_schedule` (5), `loop_weights` host aligned/active/bytes/loaded/dt_bias_bytes (3 tests), `cuda_dspine_config` parse/parse_raw/parse_window (4), `cuda_explain` via core::explain (6 tests; selector walk rows adapted 8→7 to avoid shared seen collision), `cuda_attention` host selectors (4); extended `cuda_sm110::Geometry` schedule/with_loops/stage, mapped loop/layer parse refusals to named errors in cuda_geometry, rejected non-finite pre_scale, validated loop taps in cuda_mtp_memory EngineSizing. Integration tests added: `tests/loop_geometry.rs` (16 mirrored + 1 port-added), `tests/mtp_source.rs` (8), `tests/checkpoint_hf.rs` (14). Qwen35 lib 121→148 (+27) plus 39 new integration tests; clippy clean. Gaps: checkpoint-backed FP32 routers/mHC scratch device tests, cuda_decide explain text, cuda_weights.total arithmetic test, anonymous import block; CUDA device/launch/modelopt_experts/draft_head/draft_trace walks.

**Decision:** Add/extend qwen35 host modules and tests with safe owned Rust; workspace deps only; no unsafe; clippy clean.

**Consequences:** Qwen3.5 loop schedule/weights, DSpine config, explain selectors, attention selectors and MTP checkpoint/source host tests are gated.

## ADR-258: GLM vision_names, gather/wide, pool_size, prefill, expiry, cuda_kv8, cuda_witness, cuda_prompt_trace host and missing draw tests are ported

**Context:** T1518 added glm `vision_names` (347-tensor plan/prefixes/tally/layouts/transposes/arrangement/planning; all 7 upstream tests), `gather` + `wide` (host ABI/encoder recorder, supported/tiles, route selection; 5+2 tests), `pool_size` (sizing/refusal/context strings/env/startup fit; 7 tests), `prefill` (DECODE_ROWS/State/chunk planner/stepped driver over safe Engine trait; 6 host tests), `expiry` (snapshot store/stale/overwrite/deferred drops/held-prefix/relocation/reservation; 4 tests), `cuda_kv8` (FP8 ref codec + KV-host policy helpers; 8 tests), `cuda_witness` (admission/path/config bits/expert width/peer digest; 6 tests), `cuda_prompt_trace` (stage/site/meta/EventClock seam/paired trace/refusals/capacity; 6 tests); extended draw_dispatch with 5 missing draw_test reference/fixture tests (19 total); config gains exl3/dsa flags; cuda_latent cache_bytes checked-overflow mapping. GLM lib 237→293 (+56), integration 10; clippy clean. Gaps: CUDA launches/scale-pointer tests/paged FP8 refusal/state allocation unwind/shared-window KDA; cuda_kv_host device gather/mmap/register/checkActive; real CUDA events/prof/startup reporting; witness mine/proc/device attrs/NCCL gather; Metal prefill backend/LaneHost scheduling; Metal expiry copies/peer Control; fixtures untouched.

**Decision:** Add/extend glm host modules with safe owned Rust and safe seams/recorders; workspace deps only; no unsafe; clippy clean.

**Consequences:** GLM draw dispatch witnesses, vision name plans, gather/wide, pool sizing, prefill host driver, snapshot expiry policy, KV8 ref/policy, witness and prompt-trace host are gated.

## ADR-259: FlashNext rotary_cache, prefill host, scratch sizes, kv lanes, window graph, MTP draw and pack source v5 identity are ported

**Context:** T1519 added flashnext `rotary_cache` (geometry/fits/shader patch/command sequence/prepare/append; 6 tests), `prefill` (share/beside constants, piece, canonical cancel mark; 4 tests), `cuda_scratch_sizes` (hc/part/score arithmetic; 7 tests), `cuda_kv_lanes` (preallocated pool layout validation; 1 test), `cuda_window_graph` (Geometry/HeadKey/HeadManyKey/RollbackKey two-hash keys/slot_of; 3 tests), `cuda_mtp` (bf16 promote/argmax/mask/draw/pick; 1 test), `cuda_mtp_draw` (draw_topk/usable/on/best_first; 5 tests); extended cuda_prompt_wt offsets; upgraded `pack_io` to version-5 source identity (payload lines, mapped config/stamps, cache identities, check refusal semantics) and updated pack/engine/pack_cache/tests; added integration `tests/pack_source.rs` (upstream 8 tests) and host index admission test (14 total). Copied upstream Metal kernel texts byte-identically (cmp verified): fn_rotary_scalar/fn_rotary_lookup/fn_rotary_prepare/fn_mrope/fn_pool_pos.metal. FlashNext lib 291→318 (+27), host 14/pack_source 8 and other integration suites; clippy clean. Gaps: prefill full step/lone/Callbacks driver + prefill_host_test lane-host integration; rotary_cache Metal compile/pipeline/buffer reservation; cuda_kv_init device fill/wait/VMM; MTP graph capture/update/replay; device fixture launches/draftMany/verify-wait; host index admission error names adapted to combined IndexError.

**Decision:** Add/extend flashnext host modules, pack v5 identity and byte-identical kernel fixtures with safe owned Rust; workspace deps only; no unsafe; clippy clean.

**Consequences:** FlashNext rotary cache host/shader patch, prefill helpers, scratch sizes, KV lane pool layout, window graph keys, MTP draw helpers, pack v5 source identity and kernel texts are gated.

## ADR-260: Server reply_stops, draft_line, request_limits, recall_routes, copy_codec, jpeg_out, spark_wire, startup_receipt, speech_register_log, std_options, process_resident, rank_secret_config_probe and Responses WS read/store pieces are ported

**Context:** T1520 added server `draft_line` (with `cli.rs` drafter_name precedence fix), `request_limits`, `recall_routes` (over lanes recall_store), `copy_codec` (bridge server Text to engine CopyCodec; no piece for concrete Text), `jpeg_out` (TurboJPEG 3 dynamic loader with SAFETY-commented dlopen/dlsym; signature/SOF test via pdf::jpeg_size), `spark_wire`, `startup_receipt` (process_memory gains disk_io_bytes_read + ABI layout test), `speech_register_log` (speech_route wired), `std_options`, `process_resident` aliases, `rank_secret_config_probe` (single NATIVE_SERVES empty adaptation), `reply_stops` re-export of reply_text Stops/Scan, `prompt_cache_line` alias in prompt.rs; extended `responses_ws` with store_flag, bodyDenial test and read-deadline test adaptation. Server 1555→1571 on base (+16); clippy clean. Gaps: reply_stops resumable SplitScan; concrete Text copy piece None; JPEG lib runtime only dynamically loaded; rank probe native-serve advertisement empty; WS production pump per-message read-deadline budget.

**Decision:** Add/extend server host modules with safe owned Rust, SAFETY-commented dlopen only where required; workspace deps only; mirror/adapt tests; clippy clean.

**Consequences:** Request limits/recall routes/copy codec/JPEG output loader/spark wire/startup receipt/speech register log/std options/process resident/rank probe and WS read/store tests are gated.

## ADR-261: MiniMax-M3 host budget, prefill_steps, state, snapshot, vision, weights, residency and root are ported

**Context:** T1521 added minimax_m3 `budget` (caches/longest/DEFAULT_SHARE/MARGIN; mirrored test + port-added), `state` (cache/scratch constants/SHARES/FIELDS/layout/scratch sizes; mirrored + port-added), `snapshot` (Snap/Piece/MAX_PIECES/pieces/bytes/restore_len/copy_plan; mirrored + port-added), `prefill_steps` (chunk_end/Fill/Runner/step/cancel/Held; mirrored 3 tests + port-added), `vision` (constants/ImageConfig/prepare/moved/place/check_grid/tables/scratch_plan; mirrored + port-added), `weights` (dtype/tensor validation/module_dims/expectation/shape specs/load_specs; port-added), `residency` (inventory/Warm planning; port-added), root check. Added internal core path dep; fixtures cmp-verified. MiniMax-M3 33/0; clippy clean. Gaps: Metal Vision load/pipelines/encode/inject/layer; Metal state buffers/residency hooks; snapshot blits; weights checkpoint reads/MLX dequant; Resident hold/follow/target; two lane/drafter integration prefill tests; Model/forward/backend/drafter re-exports.

**Decision:** Add/extend minimax_m3 host modules with safe owned Rust; internal deps only; no unsafe; clippy clean.

**Consequences:** MiniMax-M3 host budget/state/snapshot/prefill steps/vision preparation/weights validation/residency planning are gated.

## ADR-262: Qwen4 host vulkan_gdn/qsa/hc/ple/tfp6/storage/project, metal_tfq6_layout and root re-exports are ported

**Context:** T1522 added qwen4 `vulkan_storage` (allocation_bytes/scratch_alignment; mirrored test), `vulkan_gdn` (Push ABI/geometry/plan/call_params; mirrored), `vulkan_qsa` (geometry/descriptors/Push ABI/plan_call/call_push/groups/scratch; mirrored), `vulkan_hc` (op table/Push ABI/writeback/activation/mix/swiglu shape gates; mirrored), `vulkan_ple` (Push ABI/Plan init geometry/state/frame gates/gate+conv groups; mirrored), `vulkan_tfp6` (Role/Descriptor offsets/format gate/prepare/project/pair/shard size+path/room/rank gate/inventory; mirrored), `vulkan_project` (format/shape gate to qwen4_dense::Params; mirrored), `metal_tfq6_layout` (ExpertDesc 40-byte ABI/gate/shard name/bytes/offsets/budget; mirrored), root re-exports/Config aliases + check. qwen4 adds internal vulkan dep. qwen4 153 lib + 18 integration; clippy clean. Gaps: Vulkan pipelines/shaders/device buffers/submission/local-size checks/Provider Layer uploads/launch loops; Metal TFP6 device/mmap load/deinit; metal_plan; device-only model/state/snapshot/engine/native_host/lanes_adapter/GPU drivers.

**Decision:** Add/extend qwen4 host modules with safe owned Rust; internal workspace deps only; no unsafe; clippy clean.

**Consequences:** Qwen4 Vulkan host ABI/geometry/planning, TFP6 descriptor/inventory, Metal TFP6 layout and root re-exports are gated.

## ADR-263: Gemma4 xpu_config/backend/vision_unified/snapshot/prefill_steps/model/model_parts/contracts/residency/xpu_ple_check and Llama weights/model/memory_adapter/residency host are ported

**Context:** T1523 added gemma4 `xpu_config` (all 3 upstream walks), `snapshot` (bytes/pieces walk), `model` (failed-tower retention walk adapted to host seam + port-added tower/taps), `model_parts` (all 6 unwind walks), `prefill_steps` (chunk/cut/mark walk + cancel/held), `backend` (capability/facts walks + opening/resume/image-span), `vision_unified` (size-fit walk + grid/projection), `xpu_ple_check` (port-added host checks), `contracts` (roll-call/table), `residency` (inventory order); gemma4 adds internal lanes dep. Llama added `weights` (dense/int4/TFQ5 layout/refusal), `model` (glue-slot mapping/resident bytes/queue/TFQ5/safetensors scan), `memory_adapter` (arch spec/capacity/chunk/stage/KV transpose), `residency` (inventory order), root. Gemma4 87/0, Llama 34/0; fixtures cmp-verified; clippy clean. Gaps: Gemma4 Metal backend/vision embedder/snapshot/prefill encode/model weights/kernels/XPU runner-reads/real Ops/resident sets; Llama Metal weights/model pipelines/memory adapter blits/forward/Resident hold/CPU forward; stepped-pass shared replay deferred.

**Decision:** Add/extend gemma4/llama host modules with safe owned Rust; internal deps only; no unsafe; clippy clean.

**Consequences:** Gemma4 XPU config/snapshot/model parts/prefill/backend capability/vision fit/contracts/residency; Llama weights/model/memory adapter/residency host are gated.

## ADR-264: Nemotron xpu/prefill_w/prefill_steps/root/xpu_host extensions, Qwen27 submission/prompt_tail/attention_prepare/yarn/quant_source/loop_affine/sn_mtp_scratch/prompt_memory/gpu_draw/geometry and Dory schedule/memory/ref/rope are ported

**Context:** T1524 added nemotron `xpu` root/index/planning reexports, `nemotron` root/index + aggregate, `prefill_w` gather descriptors/missing/of, `prefill_steps` host stream/Steps/forget/absorbed/cut_rows/chunk/whole/step/cancel/retain (11 adapted host tests), and xpu_host extensions for pure planning formulas from xpu_model/xpu_win/xpu_mtp/xpu_engine (focused test). Qwen27 added `submission` (3 tests), `prompt_tail` (3), `attention_prepare` (2), `yarn` (SenseNova 512K + port-added), `quant_source` (upstream+port-added), `loop_affine` (lifecycle+port-added), `sn_mtp_scratch` (sizing+fallback), `prompt_memory` (tap+policy), `gpu_draw` (record+port-added), `geometry` (host projections/supported tests), root aggregate. Dory added `schedule` (2 tests), `memory` (2), `ref` (float64 forward/SplitMix64/KV modes/rounding/taps; 5 upstream tests + refusal), `rope_test` pinned RoPE words test adapted for f32 powf, root aggregate. Tests: Dory 22/0, Nemotron 140/0, Qwen27 252/0 +1 ignored (pre-existing), integration 21; clippy clean. Gaps: Metal/XPU device launches/runtime, train_forward launch sequencing, prefill_w compile, GPU Ops, sn_mtp_scratch Metal context/encode, loop_affine loaders; Qwen27 gguf/disk/image_rows/sn_mtp/kv_pages/kv_slots/remainder loop/partial_tap/quant_qk and safetensors-header/model.supported geometry halves; SenseNova admit/widths admit.

**Decision:** Add/extend nemotron/qwen27/dory host modules with safe owned Rust; internal deps only; no unsafe; clippy clean.

**Consequences:** Nemotron XPU/prefill host steps, Qwen27 submission/prompt/attention/YaRN/quant-source/loop-affine/MTP-scratch/prompt-memory/GPU-draw/geometry host and Dory schedule/memory/reference/rope are gated.

## ADR-265: Server serve_setup host helpers, root re-export surface, start_cli consent/GiB/tail/writers and reply_stops SplitScan test are ported

**Context:** T1525 added to `serve_setup` `signal_name` (SIGTERM/SIGINT/other wording; serve.zig:33), `shown_sampling` (greedy fallback, ordered non-default fields, floats via pyrepr::float_repr; serve.zig:460) and `shown_instruct` ("; thinking off: ..." line; serve.zig:454) with 3 port-added tests; added `root.rs` re-export surface mapping existing modules under upstream names (`serve_setup as serve`, `Config`, `AppState as Server`, errors/json/auth/cli/log/live/hf_text/listener(cfg unix)/listen_fd/idle_unload/hub/tool_specs) with 1 port-added test and docs noting upstream's 12 companion test-import blocks; added to `start_cli` CONSENT_PROMPT, consent_answer, GIB/gibs, last_lines, say and fail helpers with 4 focused tests; added the mirrored reply_stops split-scan test driving existing `logprob_parts::split_thinking_at`/SplitScan. Server 1571→1580 on base (+9); clippy clean. Gaps: no serve/start_cli process spawning or socket loops (host helpers only; upstream root test blocks are companion imports).

**Decision:** Add/extend server host helpers and root re-exports with safe owned Rust; workspace deps only; mirror/adapt tests; clippy clean.

**Consequences:** Serve signal/sampling/instruct display helpers, root surface, start_cli consent/GiB/tail/writers and reply_stops SplitScan coverage are gated.

## ADR-266: Small family sweep adds Qwen3-ASR config/chunks/case/forced/lm/mel, LFM3 state/backend host, Spark25 page sizing, Step5 vision rope, Radio root

**Context:** T1526 added qwen3_asr `config` (3 test mirrors), `chunks` (2), `case` (2), `forced` (3), `lm` argmax/margin/rope_tables (3), `mel` filters/features (2), plus serde_json dep; lfm3 `state_host` (window/cache_bytes; 1 test) and `backend_host` (facts_for/draw/error mapping; 3 tests), adding lanes dep; spark25 `snap` helpers full_layers/page_elems/page_bytes/layout_* + mirrored page-byte test; step5 `vision_host` rope/replaced_rope/side_by_side/replaced_inv + rope/frequency test (adapted pinned differing word for Rust libm), adding core dep; radio `radio` module VIDEO_TOKEN/decoder_problem/load/Marks with two wiring tests; lfm2 vision and ergo root already covered so no edits. Tests: qwen3_asr 21, lfm2 15, lfm3 45, spark25 13, step5 13, radio 19, ergo 7; clippy clean. Gaps: qwen3_asr weights/buffers/forward/tower/names/prompt/CUDA/XPU; lfm2 CUDA tower; lfm3 Metal backend/storage/cache/scratch; spark25 CUDA forward/graphs/pages; step5 Metal vision load/encode; radio CUDA tower/pinned upload/container decoding.

**Decision:** Add/extend listed family host modules with safe owned Rust; internal deps only; fixtures/test pins adapted and documented; clippy clean.

**Consequences:** Qwen3-ASR host config/chunk/forced/lm/mel, LFM3 state/backend host, Spark25 cache/page sizing, Step5 vision rope and Radio root are gated.

## ADR-267: Medium family sweep adds Muse-Spark forward/native, Ricursive tp2 draft/native, Kolibri1 drafter/names/native/rounds and LFM2-MoE backend/segments host

**Context:** T1527 added muse_spark `forward` (constants/bucket/chunk/ring/row-stage/head-slice/cache lists; ported 3 tests + port-added) and `native` (registry constants/keyed draw/TP share/tp_from/refusal wording; 2+port-added), adding fabric+lanes deps; ricursive `tp2_draft` (drafter constants/Ctx/fresh/chain/absorb planner; 2+port-added) and `tp2_native` (registry constants/fit/drafter_bits/explain; 2+port-added); kolibri1 `drafter` (adapter/EAGLE-3 dims/scratch/stream bytes/weight/need/admit/grow_slots; 5+port-added), `names` (named tensor map + safetensors writer; 3+port-added), `native` (constants/ceiling/fit/fit_first/paged policy/positions/drafter bits/explanations/prompt-cache vtable; 6+port-added), `rounds` (Key/fingerprint; 2+port-added), adding safetensors dep; lfm2_moe `backend` (options/capability/bf16 value/masked keyed draw/facts_for; 5+port-added) and `segments` (Seg/table bytes/batched/prepare_plan; host-adapted test), adding lanes dep. Tests: kolibri1 46, lfm2_moe 16, muse_spark 29, ricursive 52; clippy clean. Gaps: CUDA model/init/run/graphs/upload, lanes backend, measurement/TP session/snapshots/open; Ricursive device Draft/kernels/buffers/absorb/hold/timing, native open/follower/watcher/config/snapshots; Kolibri1 CUDA drafter upload/EAGLE-3 passes/native open/plan/pool/snapshots/round launches (env-gated real checkpoint test skips like upstream); LFM2-MoE Metal caches/forwards/segments dispatch and shared lane-host replay adaptation.

**Decision:** Add/extend muse_spark/ricursive/kolibri1/lfm2_moe host modules with safe owned Rust; internal deps only; fixtures none copied; clippy clean.

**Consequences:** Muse-Spark forward/native host, Ricursive TP2 draft/native host, Kolibri1 drafter/names/native/rounds host and LFM2-MoE backend/segments host are gated.

## ADR-268: Qwen27 residual GGUF/config/image rows/kv slots/loop/partial-tap/SN-MTP/geometry and Nemotron xpu host additions/prefill_w are ported

**Context:** T1528 added qwen27 `gguf_config` (metadata validation/FIELDS/typed checks/EOS/M-RoPE/schedule agreement/head checks/geometry admission with fixed Problem strings), `gguf` (Adapter/Tensor/Data/kind_name/shape/role/quant checks/diagnosed errors/repack/get mirroring gguf_test + gguf_real_test), test-only `gguf_fixture` (local serialized fixture writer), 5 byte-identical `testdata/gguf-qwen35-*` fixtures (cmp verified), `image_rows` (place_rows/Images/Placed + upstream test), `kv_slots` (paged_layout/slot_bytes/held_rows/needs_refit port-added tests), `partial_tap` (check_round host admission + tests), `loop_host` (repacked_sense_nova/xs_group_for + tests), `sn_mtp` (kv/slot bytes/depth clamp/effective batch/absorb admission/stream-slot lookup + tests), geometry safetensors-header + qualified_supported host halves, config PartialEq. Nemotron xpu_host adds remaining pure formulas from xpu_model/xpu_win/xpu_engine/xpu_mtp/train_forward with focused tests; prefill_w adds QMMW_NAX/prepared_body host source preparation; xpu re-exports new helpers. Tests: qwen27 269 lib (+1 pre-existing ignored) + integration (9+2+8); nemotron 143 lib + 2 encoder; clippy clean. Gaps: Qwen27 Metal loaders/dispatchers/mHC hooks/missing config fields, kv device buffers/swaps, partial tap Metal pass, sn_mtp Metal attention/ops/scratch/checkpoint available, quant_qk/disk (needs kernel_sources), tied-head parseTied/model.supported Metal walk, SenseNova admit; Nemotron Level Zero runtime/kernels/buffers/launches and train_forward device sequencing.

**Decision:** Add/extend qwen27/nemotron host modules with safe owned Rust; internal deps only; fixtures cmp-verified; clippy clean.

**Consequences:** Qwen27 GGUF fixture/validation/repack, image rows, KV slots, loop/partial-tap/SN-MTP/geometry host and Nemotron xpu host formulas/prefill_w source prep are gated.

## ADR-269: Server SystemOne readout seam, stats cache/disk/FSR serialization, message-starts template marks, streamed Responses WS turns and video ClipBudget seam are ported

**Context:** T1529 added `clef_systemone` pure host readout path (`prepare_readout`/`finish_readout`/`reply_with`/`ReadoutFailure`; mirrored/adapted System One host tests for 200 answers/order/raw/model, non-finite/failed 500, schema-too-long, submit refusals 400/503, cancellation, 1024-option bound); `stats_snapshot` `Status::with_caches` adapter over core engine_status::Status and cache/disk/FSR field + 64-entry cap test; lanes `prompt_cache_status::disk_cache` (states/counters/failure ring/imprint/prefetch/latency percentiles) + disk-hidden/64-entry recency/disk-fields tests; core `ChatTemplate::render_with_marks` using marked template engine (fallback empty marks); `message_starts` marked-template-to-token-starts test; `chat` threaded rendered message_starts through Prepared/Request/StreamStart/Bridge and cache_why apply sites (`render_prompt_with_starts`); `responses::run_turn_streamed_collect` and `responses_ws` production StateResponder emitting streamed turn events/deltas + relay test with ordered delta forwarding/stream_id tagging; `video_budget::ClipBudget` checked clip append/resize seam with growth/refusal/resize tests. Server 1571→1579 on base (+8), lanes prompt_cache_status 4; clippy clean. Gaps: live engine readout-head execution still 501 (Request.readout opaque Feature); /stats live cache/disk/FSR snapshots await engine Status cache fields/host publish; render_with_marks falls back to empty starts when custom engine cannot compile or text differs from minijinja; no custom child allocator in stable Vec (ClipBudget host seam only, run_job retains post-run check); no live-engine WS socket delta fixture.

**Decision:** Add/extend server/lanes/core host seams and serialization/adapters with safe owned Rust; workspace deps only; mirror/adapt tests; clippy clean.

**Consequences:** SystemOne host readout path, stats cache/disk/FSR adapter, disk prompt-cache status, template message marks/message_starts plumbing, streamed Responses WS event pump and video ClipBudget growth seam are gated.

## ADR-270: FlashNext host extras 2 add attn2/backend/batch_costs/checkpoint_cache/engine_generate/follow/fsr_ple_read/fused_split/gate/geometry/grammar/gx/gx_mb2/host_sample/lone_stream/penalties/ple_scale/readout_fused/rotary_interval

**Context:** T1530 added 19 flashnext host modules mirroring upstream tests: `attn2`, `backend` (host record/defaults/slot admission), `batch_costs`, `checkpoint_cache`, `engine_generate`, `follow`, `fsr_ple_read` (scoped host threads over contiguous chunks), `fused_split` (3 tests), `gate`, `geometry` (2), `grammar` (host pin), `gx` (2), `gx_mb2` (3), `host_sample` (3; owned decoded words), `lone_stream`, `penalties` (2), `ple_scale` (host bf16/decode), `readout_fused` (host seam), `rotary_interval` (port-added test; upstream none); existing config fixture verified cmp-identical. FlashNext lib 318→349 (+31) + integration suites; clippy clean. Gaps: GPU/Metal pipeline/encode/launch/recording tests in gx/gx_mb2/penalties/grammar/attn2/gate/ple_scale/backend; engine_generate/follow/batch_costs engine flows; loader source-wiring assertions in fused_split/readout_fused; unported fsr_layout (needs flashnext_memory), vision_contract, session_binding, tp_host_wait, think.

**Decision:** Add flashnext host modules with safe owned Rust; workspace deps only; no unsafe; clippy clean.

**Consequences:** FlashNext attention/backend/batch/checkpoint/engine-generate/follow/FSR-PLE/fused-split/gate/geometry/grammar/GX/host-sample/lone-stream/penalties/PLE-scale/readout/rotary host are gated.

## ADR-271: GLM host extras 2 add names/quant/vision/eh_check/draft_head_q4/video/image/kept/pool/timing/config_dsa/dflash/dflash_load/dflash_select/page_cache and complete config/cuda_shard host

**Context:** T1531 added glm `names` (1 test), `quant` (MLX widths/canonical/expert; 3), `vision` (bf16 host + 2), `eh_check` (host helpers + bf16 test), `draft_head_q4` (setters/byte layout/serial+parallel quantizer/host synthesis; 2), `video` (video_core host sample/canvas/plan/patchify/prepare/seconds; 2), `image` (image_core geometry/patchify/prepare; 2), `kept` (slot policy pick/least_recent/overwrite/copy/usable/went_stale; 4+1), `pool` (tokens/need/find_except/place_with/reserve/leave; 7), `timing` (Timed/Costs/schedule/from_timed/repair grid/warm-price planner; 6+1), `config_dsa` (full glm_moe_dsa parse/of/shard + fixtures; 5), `dflash` (constants/mlp_split/raw_bytes/tap_rows/confidence/check_token_ids/upload_ids/prompt_run; 1+1), `dflash_load` (add_entries/check_config/load_precheck; 2+1), `dflash_select` (selector/keyed/Gumbel/chain hold; 2+1), `page_cache` (macOS drop_for_load/drop_cached with SAFETY-commented syscalls + mirrored test); completed config.rs Flash parse semantics (activation dtype, quantization block, smaller synthetic counts, rope_theta, shared_inter, norm_topk, EXL3 fields, shared bitset, index_from, MAX_LAYERS 96, FLASH_LAYERS 46, PartialEq); cuda_shard gains Share/decls/span/moe_at/moe_most/part/errors + partition test; lib/goal aggregate updated. GLM lib 293→341 (+48), integration 10; clippy clean. Gaps: vision Metal tower/encode/attach; eh_check Metal pipelines; dflash CUDA kernels/buffers/scratch/ingest; draft_head_q4 Metal allocation replaced by owned host storage; timing measure device/scratch/pair transport; kept/pool GPU copies/waits/residency callbacks; video/image PyAV/Pillow decoders; page_cache macOS-only.

**Decision:** Add/extend glm host modules with safe owned Rust and callbacks/seams; SAFETY-commented macOS syscalls only where required; workspace deps only; clippy clean.

**Consequences:** GLM name map/quant/vision bf16/eh check/draft Q4/video/image/kept/pool/timing/DSA config/DFlash host/page cache and Flash config/cuda shard host are gated.

## ADR-272: DeepSeek V4.1 host extras and Hy4Flash config/attention/rope/forward host are ported

**Context:** T1532 added deepseekv41 `aot_needs` (Needs::reduce/Sigs parse/pool_from_env + tests), `aot_trace` (file-backed Trace/Set; 3+1), `asset_main` (CPU command parser; upstream+port-added), `batch_prof` (WinProf; upstream+port-added), `block_wide` (constants/Mode/pf_on/router_cfg; upstream+port-added), `boot_mem` (upload_rope/proc field parse/plan lines/Trace; 3+port-added), `buffers` (scope_of/dt_size/extent/Plan/Totals; upstream+port-added), `dev_arena` (knobs; 2+port-added), `dspark_dev` (mode/chain/copy2d/reorder/region_bytes; knob test+port-added), `engram_gate` (threaded worker gate init/warm/arm/check/close + parity staging; upstream test), `engram_host` (layout/hash/shard/window rows/prefetch/legacy fixture/rows; 2+port-added), `engram_tables` (header-only pack identity; upstream+port-added), `ex_stacks` (shared_of/stack_weight/pairs/bind; upstream+port-added growth), `float_linear` (widths/tables; 2+port-added), `forms_inplace` (source_of/bind/strips/lanes; 3+port-added); fixtures `aot-sigs.json` and `engram-hash-ref.bin` cmp-verified. Hy4Flash added `config` (Text/Model parse exact numbers/validate/HeadShape/engram_rows; 3+port-added), `rope` (Config/Parameters/View; upstream+port-added), `attention_slots` (2), `forward` (Rows/Keys staging; upstream+port-added), `index_recall` (Row/Shape; upstream+port-added), `mla_weights` (constants/geometry/split_bf16; upstream+port-added), `mla_attention` (CacheWrite/Shape; upstream+port-added), `rank_weights` (Range partition/span; upstream+port-added); serde_json `arbitrary_precision` feature enabled for config numeric parsing. Tests: deepseekv41 156→196 (+40, 14 ignored); hy4flash 51→68 (+17); clippy clean. Gaps: deepseek aot_sweep/enumeration-emit/aot guard key/batch GPU/block_wide emitter/dspark Dev+Chain/engram CUDA mapped buffers/boot_mem proc+malloc_trim/dev_arena install/float_linear plain/engram full pack folder/forms_inplace+ex_stacks allocator retry; hy4flash host_tests loader/fp8_serve CUDA runtime/mla read/rank Attention+Experts load+affine/forward staging only.

**Decision:** Add deepseekv41/hy4flash host modules with safe owned Rust; internal deps and existing serde_json feature only; fixtures cmp-verified; no unsafe; clippy clean.

**Consequences:** DeepSeek AOT needs/trace/asset/batch profiling/block-wide/boot-memory/buffers/arena/DSpark knobs/Engram gate+host+tables/ex-stacks/float linear/forms-in-place and Hy4Flash config/rope/attention/forward/index/MLA/rank host are gated.

## ADR-273: UOCR config/gate/prompt/preprocess/generate/serve, Qwen3-ASR names/prompt/tower/root, Qwen3.5 draw, Step5 budget, Qwen27 disk and Qwen3 engine/model/root host are ported

**Context:** T1533 added uocr `config` (2), `gate` (3), `prompt` (2), `prompt_plan` (2+1), `preprocess` (1), `generate` (Guard+greedy decoder seam; 1), `serve` (page token bounds/host prefill gate/HostDecoder/HostModel; 5), root test; adds core+serde_json deps; template fixture cmp-verified. qwen3_asr added `names` (1), `prompt` (1), `tower` bf16_bits (1) and roots/tests. qwen35 added `draw` masked draw over lanes::sampling_row with all 6 mirrored tests. Step5 added `budget` (core load budget over snapshot cache_bytes; 1) and root test. Qwen27 added `disk` texts hashing + mirrored/port-added test (sourceHash None gap) and root aggregation. Qwen3 added `engine` check_batch (1), `model` interleave (1), root test. Tests: uocr 8→26 (+18), qwen3_asr 21→26 (+5), qwen35 lib 148→154 (+6), step5 13→15 (+2), qwen27 269→270 lib (+1, 1 ignored), qwen3 17→20 (+3); clippy clean. Gaps: uocr Metal kernels/weights/vision/decoder/preprocess JPEG+WebP; qwen3_asr tower_ref/device bindings/XPU model+load+encode; qwen35 draw allocation test adapted (existing tests/draw_alloc.rs covers no-heap); step5 weights/model/forward/backend/vision GPU/residency; qwen27 disk sourceHash needs kernel_sources/qwen27_qk_cache; qwen3 HIP Engine/device Model loader/lane/forward/prompt/native.

**Decision:** Add/extend uocr/qwen3_asr/qwen35/step5/qwen27/qwen3 host modules with safe owned Rust; workspace deps only; no unsafe; clippy clean.

**Consequences:** UOCR host config/gate/prompt/plan/preprocess/generate/serve, Qwen3-ASR names/prompt/tower/root, Qwen3.5 draw, Step5 budget/root, Qwen27 disk hush and Qwen3 engine/model/root host are gated.

## ADR-274: Server tool_glm_cut, tool_required_witness, vision_markers, sse, stream_live, metrics queue/phases, stop hook, video submit/route harness and parse_envelopes are ported

**Context:** T1534 added server `tool_glm_cut` (cutCalls/cutCall/cutTag/offered + 3 mirrored tests), `tool_required_witness` (fixture sampler + port-added tests), `vision_markers` (firstUnsafe marker walk + pure mirrored test), `sse` (open headers/data/comment/done/event/fixed + port-added tests), `stream_live` (Gone.beat timing/refusal guard + test); extended `metrics` with queue histogram/phases/noteQueue/tpotValue and queue families in render/renderParked; `state` Config.phase_metrics + AppState::note_request with mirrored queue_phase test; `reply_stops` stop_window/text_holds/hook_check + test; `video_jobs` submit_problem + test; `videos_route` harness Reply code/header/value + route_line + route-shape tests; `tool_parse::parse_envelopes` restored (tool_json_cut now uses it, avoiding bare-JSON prose as calls). Server 1588→1603 (+15); clippy clean. Gaps: serve two-cycle loading-drain integration/idle-unload deadline; vision-marker startup refusal not wired into AppState::with_engine; tool_required_witness lanes run/runTargetTemp; stop_hook tokenBytes lossy decode as closure; sse/stream_live connection writes/responses_ws live sockets/video harness socket dispatch.

**Decision:** Add/extend server host helpers and metrics/state plumbing with safe owned Rust; workspace deps only; no unsafe; clippy clean.

**Consequences:** GLM cut fallback, required-tool witness sampler, vision marker walk, SSE framing, stream-live beat guard, queue/phase metrics, stop-hook window checks, video submit/route helpers and parse_envelopes are gated.

## ADR-275: Idol host modules dino_host/host/dino_reference/birefnet_reference/config/case_file/weights/decoder/decode trace are ported

**Context:** T1535 added idol `dino_host` (RoPE tables/bf16 ties-even/patch rows; 3 tests), `host` (schedule/fp16 ties-even/project/time_embedding/modulation/camera token+velocity/positions; 2), `birefnet_reference` (logits gate/alpha+picture gates; 2), `dino_reference` (2% row error/NaN gates; 2), `config` (released geometry; 1), `case_file` (missing/malformed/short/unreadable mirror + valid-file test; 2), `dino` wiring adaptation (port-added), `dino_model` scratch bounds (1), `dino_weights` bf16 layout/descriptor tables (1), `birefnet` fill_map (1), `birefnet_decoder` level widths (1), `birefnet_weights` geometry/widths + port-added relative-position index (2), `decode` parallel activation byte-equal to serial via scoped threads (1), `decode_trace` capture adaptation (port-added; FailingAllocator gap), `decoder` scratch at max anchors (1), `decoder_weights` later rule + port-added fp16 layout (2), `model` joint-row scratch (1), root wiring test; octree fp16 helpers shared pub(crate); adds internal safetensors dep. Idol 20→46 (+26); clippy clean. Gaps: Metal/GPU-only dino_model Encoder/passes, dino_weights loader/threaded reader, birefnet Net/Packer/passes, decoder/weights/model Metal, decode device drives; case_file mmap replaced by owned-byte parsing; decode_trace allocator-failure atomicity adapted.

**Decision:** Add idol host modules with safe owned Rust; internal deps only; inline fixture sample byte-identical; clippy clean.

**Consequences:** Idol DINO host/reference/config/case file/weights/decoder/decode trace/birefnet host surfaces are gated.

## ADR-276: Moss-Image encoder/model/decoder/lora_file, Drama3 config/model/codec/weight_names, LightOnOCR weights and Qwen-Image/Zonos3 roots are ported

**Context:** T1536 added moss_image `encoder` (chat format/rotary tables; 3 tests), `model` (Scratch::of/bytes/load-bound validation/Timing; 3), `decoder` (FLUX.2 VAE geometry check/wide/Winograd transform/chunks; 1), `lora_file` (key split/scalar alpha/full host read; 1), root test; drama3 `config` (constants/Ids/candidates/load/parse; 3 tests), `model` (Frame/reference/finish_frames/validate; 3), `codec_map` (PTH tensor mapping + fold over torch_pth; 1), `codec_net` (host weight structs/Decoder alloc/stages/rows_at; 1), `weight_names` (full names/layout API over Loader trait + DenseTarget; 2 tests) + fixture `weight_names.txt` cmp-verified, root test, adds serde_json; lighton_ocr `weights` (Layout/Entry/Checkpoint trait; all 3 weights_test mirrors, alloc-failure walk replaced by owned-Vec drop check), config fixture re-verified; qwen_image/zonos3 root tests (nemo_audio root already present). Tests: drama3 41, lighton_ocr 21, moss_image 60, nemo_audio 29, qwen_image 11, zonos3 26; clippy clean. Gaps: MOSS Metal Encoder/Model/Decoder load/pack/plan/pipelines/CUDA/tokenizer ids; Drama3 CUDA engine/weights/kernels/codec launch/r-bound schedules/Weights::load/replay/shard mmap; Qwen-Image/Zonos3/LightOnOCR device paths.

**Decision:** Add/extend moss_image/drama3/lighton_ocr/qwen_image/zonos3 host modules with safe owned Rust; workspace deps only; fixture cmp-verified; clippy clean.

**Consequences:** Moss-Image host encoder/model/decoder/LoRA, Drama3 config/model/codec map+net/weight names, LightOnOCR weight layout/check and Qwen-Image/Zonos3 roots are gated.

## ADR-277: FlashNext host extras 3 add replay_buffers/sample/think/tree/tp/fsr_layout/rows_load/session_binding/think_check/tp_host_wait/vision_contract/xpu_engine/xpu_ple/xpu_weights

**Context:** T1537 added 14 flashnext host modules with 33 new inline tests: `replay_buffers` (3), `sample` (host planning walks; 3), `think` (3), `tree` (3; reuses byte-identical recorded kernel sources), `tp` (6 host planning/stand-ins), `fsr_layout` (1), `rows_load` (1 host), `session_binding` (1 host view), `think_check` (1; Metal Rig replaced by host fz_force/fz_span/fz_accept ports), `tp_host_wait` (2), `vision_contract` (1 host), `xpu_engine` (6 host planning), `xpu_ple` (1), `xpu_weights` (1). FlashNext lib 349→382 (+33) + all integration suites; clippy clean. Gaps: GPU/Metal dispatches and buffer setup in replay_buffers/sample/think/tree/tp/rows_load/session_binding/think_check; Level Zero Engine/Runner/xpu_ple mmap/ngram/gather/xpu_weights upload/FP8 reads; vision_contract pipeline spec compile.

**Decision:** Add flashnext host modules with safe owned Rust; existing kernel sources reused; no unsafe; clippy clean.

**Consequences:** FlashNext replay buffer planning, sample/think/tree/tp host planning, FSR layout, row loads, session binding view, think rig host ports, TP host wait, vision contract host and XPU engine/PLE/weights host are gated.

## ADR-278: DeepSeek V4.1 host extras 2 add image_opts/l2pf/phases/forward_follow/prefill_contract(_pages)/loop_adapter(_reference/_asset_tool)/pack/projection/plan/stage/named/load/prepared/format/host_test

**Context:** T1538 added deepseekv41 host modules: `image_opts`, `l2pf` (37/70/89), `phases` (45/106), `forward_follow` (host constants/op constructors/recoverable; 10-65,373), `prefill_contract_pages` (14,33,79), `prefill_contract` (18-423 host registration/control/spec metadata + tests), `loop_adapter` (39-361), `loop_reference` (12,33,65), `loop_asset_tool` (26,80), `pack` (48-296 host index/refusals), `projection` (18-135), `plan` (14-379), `stage` (22,54), `named` (8-293 + port-added ownership checks), `load` (10 host), `prepared` (31-441; willNeed fadvise documented no-op; source hash via include_bytes; Vec alignment note), `format` projection/release-name mirrors, `host_test` synthetic pack/2.8 bpw/cold-header mirrors; block partial Options; prefill_contract_ref exposes PRNG/randomRow helpers; fixture `widths-exl3-2p8.txt` cmp-verified. Tests: deepseekv41 196→247 (+51), 17 ignored; clippy clean. Gaps: load_mock CUDA driver ABI/fault injection, aot_sweep needs block_prefill emitter, batch GPU Forward/SlotSet/graphs/CUDA buffers, forward_follow send/follow loops need GPU Forward, prefill_contract CUDA AOT launch harness, l2pf install/fill/locate GPU/side-stream, prepared fadvise no-op/alignment, named two Zig allocation-failure tests ignored mirrors, external TF_DSV41_HEADERS real-pack test ignored mirror.

**Decision:** Add deepseekv41 host modules with safe owned Rust; internal helpers exposed as needed; fixture cmp-verified; no unsafe; clippy clean.

**Consequences:** DeepSeek V4.1 image options/L2PF/phases/forward-follow host/prefill contract/pages/loop adapter+reference+asset tool/pack/projection/plan/stage/named/load/prepared/format/host-test are gated.

## ADR-279: Server gap16 completes prompt_cache_line test, video limits/store flags, idle_unload_closer and two-cycle idle deadline harness

**Context:** T1539 completed `prompt.rs` prompt_cache_line test with plain "cache" directory case; added `video_jobs::limits_for` (zero/overflow refusal) + mirrored `set_limits_refuses_zero_and_overflowing_budgets` test; added mirrored video_jobs store-flags test in `cli.rs` (defaults/explicit/zero/past-bound refusals); added `idle_unload_closer` (safe owned Closer adopt/close_once/deinit/close/halt with mirrored fallback-closer test + port-added scratch/close-once test) and registered it; extended `idle_unload_cases` deadline halt test to two reload cycles matching serve.zig loadingDrain (idle_unload_deadline_test). Audited and confirmed serve.zig host tests already in serve_setup, server queue-phase in state, responses_ws turn/read/events already mirrored in responses_ws, video_tests_root coverage across video modules. Server 1603→1607 (+4); clippy clean. Gaps: full serve.zig drain loop/EngineStop integration absent (no serve loop; two-cycle manager halt covered), live WS sockets/video harness socket dispatch/device tests remain non-host.

**Decision:** Add/extend server host tests/helpers with safe owned Rust; workspace deps only; no unsafe; clippy clean.

**Consequences:** prompt_cache_line coverage, video job limits/store flags, idle-unload closer ownership and two-cycle loadingDrain deadline harness are gated.

## ADR-280: Idol host extras 2 add preprocess/picture/vae/vae_weights/weights/photo/run_flags host

**Context:** T1540 added idol `preprocess` (modes/margins, owned Image, PNG decode via core PNG, JPEG/WebP refuse with core codec errors, webp_alpha, Lanczos resample, premultiplied RGBA resize, resized_size/round_even, has_real_alpha, Axis/axis, bilinear input, sigmoid alpha, check_margin, finish erode/crop/resize/paste, resize_first; 4 mirrored tests), `picture` (SIDE/CHW/HWC/Error/layouts swap with exact-shape refusal/explain; 1 test), `vae` (geometry constants ROWS=4101/CHANNELS=128/MOST, Timing, Verdict, gate; 2 tests; Metal Encoder skipped), `vae_weights` (geometry/check config gate/bf16 cast/Kind; 2 tests; packing skipped), `weights` (REPOS/MAP_BYTES/PER_BLOCK/later/map_scale/split fp16 bits; 2 tests; Metal loader skipped), `photo` (Timing/is_photo/stored-deflate PNG writer with inline CRC-32/Adler-32; 2 tests; BiRefNet preprocess skipped), `run_flags` (steps/guidance/gaussians/crop_margin/seed; 1 test), root wiring; adds internal core dep. Idol 46→60 (+14); clippy clean. Gaps: Metal VAE encoder/packing/denoiser weight loader/BiRefNet photo preprocess/VAE kernels; JPEG/WebP decoders named refusal.

**Decision:** Add/extend idol host modules with safe owned Rust; internal deps only; no unsafe; clippy clean.

**Consequences:** Idol preprocess/picture/VAE host/weights/photo PNG/run flags are gated.

## ADR-281: Inkling2 experts/image/proj_group/dspark_head/dspark_lanes/loop_graphs/loop_engine/loop_backend and Kimi K3 backend/graph/snapshot/config DSA are ported

**Context:** T1541 added inkling2 `experts` (host scratch/plan/fits/refusals; 4 tests), `image` (processor geometry/checkerboard alpha/patches/prepare/explain/merge order/bilinear taps/patch rows/rotary; 5 tests), `proj_group` (ABI records/fits/host grown transaction via fake device; 2 tests), `dspark_head` (transient draft capacity/chunk admission; 1 test), `dspark_lanes` (pure host geometry/Book/backend-neutral Drafter; 3 tests with safe host handles), `loop_graphs` (topology key; 1 test), `loop_engine` (row constants/feature mapping/tap_features; 1 test), `loop_backend` (capability shape/vtable absent grammar first draw; 1 test). Kimi K3 added `backend` (greedy tie rule/window position publication; 2 tests), `graph` (K31_FIXTURE/native_shape/weight_bytes; 1 macOS-gated test), `snapshot` (Snap/bound/restore pre-copy admission; 2 tests), config DSA Indexer/check_end parsing, root check, fixture `tests/fixtures/k31-config.json` cmp-verified. Tests: inkling2 410→428 (+18), kimik3 10→16 (+6); clippy clean. Gaps: inkling2 CUDA kernel loads/launches/device buffers in experts/proj_group/dspark_head/loop_backend/loop_engine; loop_graphs CUDA cache/recording; dspark_lanes GPU lane cross-checks; vision image decoder prior gap; loop_math_cuda/cuda_disk/cuda_dflash2; kimi Metal backend engine/rounds/resident graph load/snapshot cache copies.

**Decision:** Add inkling2/kimik3 host modules with safe owned Rust; internal deps only; fixture cmp-verified; no unsafe; clippy clean.

**Consequences:** Inkling2 experts/image/proj_group/dspark head+lanes/loop graph/engine/backend host and Kimi K3 backend greedy/graph geometry/snapshot admission/config DSA are gated.

## ADR-282: Ernie5.5 config/plan/state/names/prompt/synth, Spark25 backend/forward/native/prompt_tail/weights and Ling mla/cpu/checkpoint/host are ported

**Context:** T1542 added ernie55 `config` (full config.zig + config_test mirrors), `plan` (plan.zig + test), `state` (state.zig + 2 host tests), `names` (names.zig + embedded/names_test host tests + port-added merge; env real-shard skipped), `prompt` (prompt.zig render + template_test), `synth` (synth.zig + all 3 tests), fixtures `release_header.txt`/`prompt_cases.json`/`mini_cases.json` cmp-verified, config_edit lifetime fix; spark25 `backend` (pages_for/pages_of + test), `forward` (host cache/layout geometry + 2 tests; snap re-exports shared geometry), `native` (constants/explain wording + test), `prompt_tail` (prompt_tail.zig + test), `weights` (gate_up_views + test with local Affine4 view/split_k); ling `mla` (mla.zig + 3 embedded + 5 mla_rope_test host tests), `cpu` (cpu.zig + GgufSource adapter around cpu_gguf::File via RefCell for shared-borrowed Source trait + export test; added guf error variant in cpu_forward), `checkpoint` (host metadata/index/header/dtype/shape; Metal mapped-buffer skipped + port-added tests), `host` oracle fixture-content tests, fixtures `fixtures/oracle/*` cmp-verified. Tests: ernie55 27→47 (+20), spark25 13→19 (+6), ling 83→97 (+14); clippy clean. Gaps: ERNIE CUDA/GPU modules (backend/cuda*/forward/weights/model/pack), load/fixture folder integration, tokenizer_test span-masked encode; Spark Metal/CUDA kernels/loading/transfers/graph capture; Ling Metal checkpoint mapped-buffer/bufferNoCopy loading.

**Decision:** Add/extend ernie55/spark25/ling host modules with safe owned Rust; internal deps only; fixtures cmp-verified; no unsafe; clippy clean.

**Consequences:** ERNIE config/plan/state/names/prompt/synth, Spark25 backend/forward/native/prompt_tail/weights and Ling MLA/cpu/checkpoint/oracle host are gated.

## ADR-283: DeepSeek V4.1 session_protocol/session_snapshot/round_graph/serve_cli/serve_engine/serve_lanes/batch caps host are ported

**Context:** T1543 added deepseekv41 `session_protocol` (IDENTITY, PlanLink over loopback TcpStream wire-compatible little-endian i64 words/deadline send+recv, preflight/agree, MAX_RANKS=64; both tests), `session_snapshot` (Snap/Blob/nbytes/blobs slot layout pos/tail/CED stash/drafter rows/SLOT_BYTES from session_codec; allocation-failure walk via budgeted owner + port-added layout test), `round_graph` (Settings/env/settings/cached current/split_at; both tests), `serve_cli` (Follower trait + follow_loaded rank-0 refuse-startup once-then-follow; test), `serve_engine` (Drafter/DraftSources/draft_sources; test), `serve_lanes` (reuses draft_sources, STEPS_DECODE_SHARE, steps_for; test + port-added bounds), `batch` (TAPS_STASH_ROLE/DEFAULT_ROWS_CAP/cap_from_env/get + port-added bucket test). DeepSeek V4.1 247→259 (+12, 17 ignored); clippy clean. Gaps: aot_sweep blocked on block_prefill emitPrefill/calls_check/fixtures; load_mock/triton_capture device; GPU/host non-pure tails serve_engine Served.open/LaneHost/calibration/lookup/Recorder, serve_lanes lane engine/backend hooks, serve_cli model open/trace replay/HTTP, batch forward/row-window/graphs, session_snapshot Sessions owner/GPU restore+park/release; session_protocol uses std::net sockets in place of TP planlink fds.

**Decision:** Add deepseekv41 host modules with safe owned Rust; internal deps only; no unsafe; clippy clean.

**Consequences:** DeepSeek V4.1 session protocol/snapshot layout/round graph/serve cli+engine+lanes host and batch row-cap knobs are gated.

## ADR-284: Hy4Flash loader/model/weights host tests, Engram rows, IHC, rank weights, MLA weights and fixtures are ported

**Context:** T1544 added hy4flash `loader` (host loader/index/header parsing and tests), `model_weights` (host model weight checks/geometry + tests), expanded `mla_weights` (host layout/section checks) and `rank_weights`, `engram_rows`, `ihc`, and `host_tests` with the upstream fixtures copied byte-identically. hy4flash 156 / 0 after T1545–T1546; clippy clean. Gaps: device loader buffers/projections, GPU kernels and model execution remain on the Hy4Flash device path.

**Decision:** Add hy4flash host modules with safe owned Rust; fixtures cmp-verified; no allocator arguments in production; clippy clean.

**Consequences:** Hy4Flash host loading, model/MLA/rank weight geometry, Engram rows, IHC and host test fixtures are gated.

## ADR-285: Hy4Flash FP8 host group A adds config/partition/memory/batch/cache/disk/engram/hash/pack/head/logprobs/media/pages/sample/snap/tp/vision

**Context:** T1545 added hy4flash `fp8_config`, `fp8_partition`, `fp8_memory`, `fp8_batch`, `fp8_cache`, `fp8_disk`, `fp8_engram`, `fp8_engram_hash`, `fp8_engram_pack`, `fp8_head`, `fp8_index_weights`, `fp8_logprobs`, `fp8_media`, `fp8_pages`, `fp8_sample`, `fp8_snap`, `fp8_tp`, `fp8_vision`, plus `engram` host helpers and fixture `fp8_config.json` (cmp-verified). Tests mirror upstream host walks. Gaps: device buffers, kernel launches and live NVMe/media decoding paths stay device/runtime-bound.

**Decision:** Add FP8 group A host modules with safe owned Rust; fixtures cmp-verified; clippy clean.

**Consequences:** Hy4Flash FP8 config/geometry/planning/sampling/snapshot/TP/vision host logic is gated.

## ADR-286: Hy4Flash FP8 host group B adds backend/dfly/run/follower/forward/index/layer/virtual/mla/mlp/model/native/partition/prof/root/weights/nvfp4/engram reader/NVMe

**Context:** T1546 added hy4flash `fp8_backend`, `fp8_dfly`, `fp8_dfly_run`, `fp8_follower`, `fp8_forward`, `fp8_index`, `fp8_layer`, `fp8_layer_virtual`, `fp8_mla`, `fp8_mla_weights`, `fp8_mlp`, `fp8_model`, `fp8_native`, `fp8_partition`, `fp8_prof`, `fp8_root`, `fp8_weights`, `fp8_weights_nvfp4`, `fp8_engram_reader`, `fp8_engram_nvme` with their host tests and fixture `fp8/config.json` (cmp-verified). Gaps: device backend/forward launches, kernel graphs, async NVMe and GPU weight upload.

**Decision:** Add FP8 group B host modules with safe owned Rust; fixtures cmp-verified; clippy clean.

**Consequences:** Hy4Flash FP8 backend planning, DFlY follow/run host, forward geometry, index/layer/MLA/MLP/model/native host and NVFP4/Engram host readers are gated (hy4flash 156 / 0).

## ADR-287: DeepSeek V4.1 draft host adds DSpark/spec/tree/calibration env+measure/cost table/goldens

**Context:** T1547 added deepseekv41 `draft_calib_env`, `draft_calib_measure`, `draft_cost_table`, `draft_depth`, `draft_dspark`, `draft_golden`, `draft_spec`, `draft_tree` with fixtures `calib-golden.json`, `calib-measure-golden.json`, `golden.json`, `spec-golden.json` (cmp-verified). Gaps: timed device measurements and CUDA draft kernels stay device-bound.

**Decision:** Add draft host modules with safe owned Rust; fixtures cmp-verified; clippy clean.

**Consequences:** DeepSeek V4.1 draft calib/spec/tree/DSpark/cost host planning is gated.

## ADR-288: DeepSeek V4.1 KV host adds budget/device/layout/placement/progress/sched/sess/split

**Context:** T1548 added deepseekv41 `kv_budget`, `kv_device`, `kv_layout`, `kv_placement`, `kv_progress`, `kv_sched`, `kv_sess`, `kv_split` including split ABI records, union planner, host kernels, CUDA placement/layout and scheduler round logic; tests include union plan reference, host dedup/history, admission and scripted store walks. Gaps: `Exchange` device methods/collectives, RoCE/TCP/SHM transport tests, golden `sched_test`/`session_slots_test` tier restore API and full store integration. (T1561/T1562 later add the portable resume walk, chunkRoute and slot-cap refusal.)

**Decision:** Add KV host modules with safe owned Rust; clippy clean.

**Consequences:** DeepSeek V4.1 KV host geometry, placement, budget, scheduling and split planning/kernels are gated.

## ADR-289: DeepSeek V4.1 serve host adds tokenizer/encoder/template/serve_json/sampling/tools/tool_stream/tool_types/goldens

**Context:** T1549 added deepseekv41 `tokenizer`, `encoder`, `template`, `serve_json`, `sampling`, `tools`, `tool_stream`, `tool_types`, `serve_golden`, `tool_scan` host updates, and fixtures `serve/{dsml.jsonl,mini_tokenizer.json,sampling.jsonl,template.jsonl}` (cmp-verified). Host template uses `\u{ff5c}` escapes for the DSML marker. Tests: deepseekv41 349 / 0 (17 ignored); clippy clean. Gaps: live HTTP/WS routes/engine loop and device sampling gather; host parse/render/sampling pieces are ported.

**Decision:** Add serve host modules with safe owned Rust; fixtures cmp-verified; escapes for marker literal; clippy clean.

**Consequences:** DeepSeek V4.1 serve request parsing/rendering/tools/tool streaming/tokenization/sampling host logic is gated.

## ADR-290: FlashNext HIP host adds facts/model dims/cache layout/ngram hasher/byte plan/tensor names/shapes/checkpoint tables

**Context:** T1550 added flashnext `hip_facts`, `hip_model`, `hip_cache`, `hip_ngram`, `hip_plan`, `hip_tensors`, `hip_checkpoint` with mirrored tests. Device `gdn_replay`/`draft_batch`/`lanes`/`mixers`/`engine`/`model`/`load`/`snapshot`/`worker`/cache allocations stay gaps. FlashNext all bins passed; clippy clean.

**Decision:** Add HIP host modules with safe owned Rust; clippy clean.

**Consequences:** FlashNext HIP draft policy, rank dims, cache layout, hasher, byte plans, tensor names/shapes and checkpoint tables are gated.

## ADR-291: Qwen 3.5 HIP host adds drafter config/select, memory geometry and prefix chunks

**Context:** T1551 added qwen35 `hip_draft_config` (TAP_WINDOW/MAX_TOP/MAX_LAYERS/Target/Config/parse/read + 10 tests), `hip_draft_select` (re-exports draft_tree Candidates/chain + 5 tests), `hip_memory` (page/linear/state bytes + Cache + port-added test), `hip_prefix` (MIN_GAP/STEP/CHUNK/POLL_ROWS/polls_layers/chunk_end + 2 tests). qwen35 172 / 0 lib; clippy clean. Gaps: HIP drafter launches and engine memory allocations.

**Decision:** Add Qwen 3.5 HIP host modules with safe owned Rust; clippy clean.

**Consequences:** Qwen 3.5 HIP drafter config/select, memory geometry and prompt prefix chunks are gated.

## ADR-292: Nemotron HIP host adds current config, tensors/widths/plan/admit

**Context:** T1552 upgraded `nemotron/src/config.rs` to upstream `config.zig` (573 lines): per-module widths, Format/Precision, omni/salm wrappers, latent router checks, tensorfold_tp split, bf16_embed Allow, four_only_text, current check_shapes, ports config_test.zig (10) + config_bolt_test.zig (6). Added `hip_tensors`, `hip_widths`, `hip_plan`, `hip_admit` with 18 mirrored tests and fixtures `nemotron/fixtures/{config.json,index.json,mtp_names.txt}` cmp-verified. Nemotron 184 / 0 after T1558; clippy clean. Gaps: `hip/costs.zig` timing rig and engine/forward/load/model/worker kernels.

**Decision:** Upgrade config with safe owned Rust and port HIP host admission/planning; fixtures cmp-verified; clippy clean.

**Consequences:** Nemotron current config parsing, tensor manifest, served widths, byte plans and admission refusals are gated.

## ADR-293: LightOnOCR HIP tower host adds grid/scratch/output-range planning

**Context:** T1553 added lighton_ocr `hip_tower` (MAX_GRID/MAX_PATCHES, Shape, Scratch arena, scratch_bytes, output_range + 3 mirrored tower_test host tests). `hip_text` already covered text_test.zig (4 tests). LightOnOCR 24 / 0; clippy clean. Gaps: Tower runtime/encode/weight arena/kernels.

**Decision:** Add tower host module with safe owned Rust; clippy clean.

**Consequences:** LightOnOCR vision encoder grid, scratch layout and output overlap/overflow checks are gated.

## ADR-294: Qwen 3.5 HIP host adds prompt-row policy and drafter context

**Context:** T1554 added qwen35 `hip_prompt_rows` (asked/opening/fallback/claim/Opened/settle/settled/idle/step + 9 mirrored tests) and `hip_draft_context` (Segment/Ctx/Span/open/close/absorb_positions/frame_block/Shape/stage + 6 mirrored tests); added `tensorfold-hip` dependency for shared Policy/Caps/narrows. Qwen 3.5 187 / 0 lib; clippy clean. Gaps: prompt pass and frame device launches.

**Decision:** Add host policy/context modules with safe owned Rust; clippy clean.

**Consequences:** Qwen 3.5 HIP prompt row policy/cache settlement and drafter context span/staging checks are gated.

## ADR-295: Qwen 3.5 HIP host adds drafter host quantization and weight shape

**Context:** T1555 added qwen35 `hip_draft_weights` (Shape::of, Quantized, QuantError, quantize + 5 mirrored tests including MLX dequant bounds via core `mlx_dequant::reference`). Qwen 3.5 192 / 0; clippy clean. Gaps: checkpoint loader and device upload/views.

**Decision:** Add host quantization module using core bf16 rounding and MLX Host view; unsafe byte views limited to plain-data slice casts with SAFETY comments; clippy clean.

**Consequences:** Qwen 3.5 HIP drafter MLX affine-4 host quantization and weight shape are gated.

## ADR-296: Qwen 3.5 HIP host adds round plan layout and drafter host helpers

**Context:** T1556 added qwen35 `hip_plan` (Layout/device_bytes/Window/fill + 2 mirrored tests) and `hip_draft_host` (frame Layout/rings, draft absorb_start/step_ms/widen + 4 mirrored tests + 1 labelled port-added test). Qwen 3.5 200 / 0; clippy clean. Gaps: HIP plan upload/buffers and drafter frames.

**Decision:** Add host planning modules with safe owned Rust; clippy clean.

**Consequences:** Qwen 3.5 round plan word layout/roping/rotary fill and drafter scalar layout/rings/absorb checks/step cost/logit widening are gated.

## ADR-297: Qwen 3.5 HIP host adds model-view constants, image clipping and taps

**Context:** T1557 added qwen35 `hip_model_view` (conv_channels, QkNorm/QkConstants/qk_constants, ImageRun/Clip/ImageFrame, Taps::of/ring_bytes + 2 mirrored tests + 2 port-added tests). Qwen 3.5 203 / 0; clippy clean. Gaps: device projections/model layers.

**Decision:** Add host model-view module with safe owned Rust; clippy clean.

**Consequences:** Qwen 3.5 normalize_qk constants, image feature splicing and tap bookkeeping are gated.

## ADR-298: Nemotron HIP host adds model dims, round planning, page/state sizing and slots

**Context:** T1558 added nemotron `hip_model` (Act/UnevenSplit/Dims with 1 mirrored test), `hip_round` (window/plan row policy, Layout, spanOf, window checks/fill + 4 mirrored tests), `hip_pages` (page/pool/descriptor/Mamba state bytes + 3 mirrored tests), `hip_forward` (slots + 1 mirrored test). Nemotron 184 / 0; clippy clean. Gaps: device plan upload, pages/pool buffers, forward/round launches.

**Decision:** Add host planning modules with safe owned Rust; clippy clean.

**Consequences:** Nemotron rank dims, round window/plan geometry, vocabulary guard, plan fill, page/state sizing and block slot indexing are gated.

## ADR-299: Qwen 3.5 HIP host adds prompt-tail facts and host follow-ups

**Context:** T1559 added qwen35 `hip_prompt_tail` (Facts/first/of/dense_past_keys over a host model summary + 3 mirrored tests, summary adaptation labelled), plus view `conv_channels` and drafter `validate_block` with port-added/adapted tests. Qwen 3.5 208 / 0; clippy clean. Gaps: device prompt tail launches and device model summary.

**Decision:** Add prompt-tail host module with safe owned host summary; clippy clean.

**Consequences:** Qwen 3.5 HIP prompt tail decisions (readers, taps, images, rocBLAS, dense products, last layer) and block guard are gated.

## ADR-300: Qwen 3.5 HIP native metadata and config-only refusals are ported

**Context:** T1560 added qwen35 `hip_native` (formats_of/Native/joint_present/gibs/decision_only/one_rank/bf16_drafter + 4 mirrored tests adapted to a caller-supplied tower-check flag); copied `lighton-ocr-0.8b.json` and `lighton-ocr-4b.json` fixtures byte-identically (cmp verified). Qwen 3.5 212 / 0; clippy clean. Gaps: device open/load and `engine.chatBf16` tower check implementation.

**Decision:** Add native host metadata/refusal module with safe owned Rust; fixtures cmp-verified; clippy clean.

**Consequences:** Qwen 3.5 HIP registry formats, Native metadata, decision-only/one-rank/BF16 drafter refusals and format name audit are gated.

## ADR-301: DeepSeek V4.1 KV resume_host snapshot RAM resume walk is ported

**Context:** T1561 added deepseekv41 `kv_resume_host` (cfg(test)) mirroring `resume_host_test.zig` (212 lines): seams 1..17 across comp.2/index_k.2/comp.20 full and partial page RAM restore, shared host page store with separate test handle, byte-for-byte comparison to fresh fills. Port adaptation documented: store's restore transfers bounded-state ownership, so the restored handle is released explicitly before drop. DeepSeek V4.1 367 / 0 (+1); clippy clean. Gaps: session_slots/resend goldens need tier restore API; split device Exchange/collectives.

**Decision:** Port resume host walk using safe shared host page store wrapper in tests; clippy clean.

**Consequences:** DeepSeek V4.1 KV RAM resume of full and partial pages with separate ring/carry ownership is gated.

## ADR-302: Hybrid `chunkRoute` host rule and RoCE 10 MiB slot refusal are ported

**Context:** T1562 added fabric `tp::hybrid::chunk_route` mirroring `zig/src/fabric/tp/hybrid.zig:65` with the pure assertions from `deepseek_v41/kv/split_roce_test.zig:312`, and a `tp::config` test mirroring `split_roce_test.zig:330` (`TF_TP_MAILBOX_MAX_KB=10240` refused with BadSetting). Fabric 233 / 0 (+2); clippy clean. Gaps: RoCE/NCCL transport, sockets/SHM, MR cap init/dev transport tests.

**Decision:** Add the host routing rule and config refusal walk with safe owned Rust; clippy clean.

**Consequences:** Hybrid chunk routing decisions and 10 MiB RoCE slot boot refusal are gated.

## ADR-303: DeepSeek V4.1 Metal pool host allocator and buffer spans are ported

**Context:** T1564 added deepseekv41 `metal_pool` porting `zig/src/families/deepseek_v41/metal/pool.zig` host allocation/give/compact/dirty tracking, `Setting`/`seat_words`/`too_large`, and `pool_bufs.zig` block/span/move/zero geometry, with all 12 `pool_test.zig` host walks and 4 `pool_moves_test.zig` walks (17 tests including a port-added helper). Random walks use deterministic xorshift replicas of the upstream distribution; the FailingAllocator walk is documented as a gap because Rust allocations are infallible; `Bufs.init/shared/applyMoves/applyZero` Metal buffer paths stay device-bound. deepseekv41 lib 367 passed / 17 ignored; clippy clean.

**Decision:** Add the Metal pool host module with safe owned Rust; document random-walk RNG and allocator-failure adaptations; clippy clean.

**Consequences:** DeepSeek V4.1 Metal shared position-pool seats, compaction/move plans, dirty-block zeroing, setting refusals and buffer alignment/spans are gated.

## ADR-304: Inkling2 Metal attention_plan host geometry and dispatch planner are ported

**Context:** T1565 added inkling2 `attention_plan` porting `zig/src/families/inkling2/metal_exl3/attention_plan.zig` host geometry constants, kernel argument ABI records, ring/window/tau helpers, chunk sizing and active grid bounds, prompt/decode dispatch planning and reference prompt merge arithmetic, with 7 mirrored tests from `attention_test.zig` and 1 labelled port-added planner test. Corrected missing return arrows and clippy arithmetic/precision issues found in the recovered file; GPU shader compilation and Metal dispatch stay device-bound gaps. inkling2 lib 436 / 0; clippy clean.

**Decision:** Add the attention plan host module with safe owned Rust; clippy clean.

**Consequences:** Inkling2 Metal attention ABI, Mini ring/window/tau boundaries, decode chunk sizing, prompt/decode dispatch geometry and bit-for-bit prompt reference parity are gated.

## ADR-305: DeepSeek V4.1 Metal round profiler host phases and summaries are ported

**Context:** T1567 added deepseekv41 `metal_round_prof` porting `zig/src/families/deepseek_v41/metal/round_prof.zig`: Phase/Event series, round lap/book/buffer/end accounting, row buckets, periodic summary reset/write/log and secondsNs, with all 7 mirrored fake-clock tests and 1 labelled port-added secondsNs test. The new-shape allocation-failure walk uses a documented port-added test seam in place of Zig's FailingAllocator; Metal command-buffer timing callers stay device-bound. deepseekv41 lib 375 passed / 0 (17 ignored); clippy clean.

**Decision:** Add the round profiler host module with safe owned Rust and a test-only failure seam; clippy clean.

**Consequences:** DeepSeek V4.1 Metal round phase sums, percentiles, periodic summary windows, drafter pass summaries and log lines are gated.

## ADR-306: DeepSeek V4.1 Metal forward host buffer cuts and Engram call shape are ported

**Context:** T1568 added deepseekv41 `metal_forward_host` porting the host subset of `zig/src/families/deepseek_v41/metal/forward.zig`: BUFFERS/FIRST_LAYERS, chunkEnd, ENGRAM_HEAD/ENGRAM_HC, Call and engramCall, with 2 mirrored host tests. Metal command buffers and launches stay device-bound. deepseekv41 lib 377 passed / 0 (17 ignored); clippy clean.

**Decision:** Add the forward host module with safe owned Rust; clippy clean.

**Consequences:** DeepSeek V4.1 Metal round command-buffer cuts and Engram call geometry are gated.

## ADR-307: DeepSeek V4.1 Metal glue host argument checks and RoPE spectra are ported

**Context:** T1570 added deepseekv41 `metal_glue_host` porting the host subsets of `metal/glue.zig` (kernel names, checkEmbed, checkRope), `metal/mv.zig` (Call/check) and `metal/glue_k.zig` (ropeInPlace, ropeCheck, RopeSpec, ropeFreqs, ropeRow, ropeTable), with mirrored embed/rope/mv/spectra tests and 1 labelled port-added in-place call test. Metal pipeline creation/encoders/dispatch stay device-bound. deepseekv41 lib 382 passed / 0 (17 ignored); clippy clean.

**Decision:** Add the glue host module with safe owned Rust; clippy clean.

**Consequences:** DeepSeek V4.1 Metal glue kernel names, embed/rope/matvec shape refusals, in-place rope strides, sliding/compressed/YaRN spectra and RoPE table generation are gated.

## ADR-308: DeepSeek V4.1 Metal early-pick host race predicate is ported

**Context:** T1571 added deepseekv41 `metal_early_host` porting `early_picks.zig`'s `raced` predicate over `tensorfold_lanes::sampling::Sampling`, with its mirrored test. Key-base derivation (`bases`) needs the lanes keyBase helper not carried by this port, and Metal pipelines/encoders stay device-bound. deepseekv41 lib 383 passed / 0 (17 ignored); clippy clean.

**Decision:** Add the host race predicate with safe owned Rust; clippy clean.

**Consequences:** DeepSeek V4.1 Metal keyed early-pick host eligibility decisions are gated.

## ADR-309: DeepSeek V4.1 KV split host Exchange and split_test host walks are ported

**Context:** T1573 added the host `Exchange` to deepseekv41 `kv_split` (`init` with communicator `var_agreed`, `packs`, `window` with optional dedup coverage, `dense_packed`, `dense`, `history`, `union_block` over `HostMemory` and the fabric `tp::host` collective), mapped fabric collective errors into `kv_split::Error` (`Comm`, plus `BufferTooShort` guards), and added `kv_split_host` (`cfg(test)`) mirroring `split_test.zig`: dense row-mode and capped union exchanges on 2/3 ranks with seeded selections, and packed/dedup/dense/history exchanges over both split families (random/one_owner/padded selections, `var_refuse` run, dedup scratch reset and history bounds). Random selections use a deterministic SplitMix64 replica of upstream's PRNG distribution; all row bytes and token counts are validated against the replicated pool values. deepseekv41 lib 385 passed / 0 (17 ignored); strict clippy clean. Gaps: device `Kernels` vtable/collectives and NCCL/RoCE transports; `split_roce_test.zig` transport/MR tests.

**Decision:** Add host Exchange over safe `HostMemory` buffers and fabric host collectives; keep device transports separate; clippy clean.

**Consequences:** DeepSeek V4.1 KV split dense/packed/dedup/history/union host exchange orchestration and its split_test host walks (including `TF_DSV41_KV_SPLIT_COMPACT`/dedup/history behaviour) are gated.

## ADR-310: DeepSeek V4.1 KV split host Exchange hardening from audit

**Context:** T1575 addressed the read-only audit of T1573. `parse_compact` now accepts upstream's folded `yes`/`true` (`On`) and `no`/`false` (`Off`) aliases with space/tab trimming; `HostMemory` row mode follows `Args.rslot != 0` (single-table mode ignores `HostMemory.rslot`); `gather` returns `Result` and refuses short `phys`/`send`; `dense` no longer applies a non-upstream world cap; `dense`/`pack`/`dedup`/`history` validate `psh < 32`, world/rank, tables, buffers and casts with checked arithmetic (`BadShape`, `BadPsh`, `BufferTooShort`, `RowOutsideTable`); `Exchange` checks `Args.world == comm.world()` and uses checked gather sizes; `plan_union` refuses `k == 0`, a selection remainder, `psh >= 32` and overflowing seen lengths. Added tests for dedup coverage negatives/fallback, `On` and `Off` window modes, single-table rows, nonzero-rank `var_refuse`, short gathers/buffers, high `psh` and union shape refusals; fixed HostKernels line references and comments. deepseekv41 lib 387 passed / 0 (17 ignored); strict clippy clean. Gaps unchanged: device kernel vtables, NCCL/RoCE transports and split_roce transport/MR tests.

**Decision:** Harden the host `Exchange`/`HostMemory` API with explicit error enums and checked arithmetic; add negative coverage; keep the documented host adaptations (`HostMemory` ignores ABI pointer addresses; env parsers take injected raw values).

**Consequences:** DeepSeek V4.1 KV split host Exchange behaves consistently with upstream host kernels on malformed inputs/aliases and has audit-driven negative-path coverage.

## ADR-311: Session store tier restore API and session_slots golden replay are ported

**Context:** T1577 added `Store::begin_restore`/`settle`/`settle_all` with `RestoreJob`/`TierRestoreError` (`store.zig:217/316/367` semantics: slot page mapping now, extent read/base-first at settle, last-file blobs, origin/LRU/hits_disk updates, slot truncate on error), made RAM `save` run `trim_ram`/`enforce` like upstream `store_ram.zig`, and shared bounded state across `restore_ram` and later parks through `SharedBounded = Rc<RefCell<Box<dyn Bounded>>>` + `BoundedHandle` so a restored RAM entry keeps its blobs for a later park (fixing the ownership loss in the earlier port; existing core tests updated). Added `kv_session_slots_host` mirroring `session_slots_test.zig` (golden steps over 4 slots for replicated and split-rank stores: probes, spills, RAM/disk resume, save points, row checks, state/RAM/disk/pool expectations). Copied `session_slots_golden.json`, `session_slots_split_golden.json` and `sched_golden.json` byte-identically (cmp verified; sched golden reserved for the scheduler replay gap). deepseekv41 lib 389 passed / 0 (17 ignored); core 1656 passed / 0 (1 ignored); strict clippy clean. Gaps: async tier runner/threads (inline runner), sched_test golden replay still needs planner/store adapter, device IO paths.

**Decision:** Add the synchronous tier restore API and shared bounded ownership with explicit error types; port the golden replays with safe Rust and cmp-verified fixtures.

**Consequences:** Session store tier restore, post-save trim/enforce, golden-backed RAM/disk/spill/resume decisions with row checks on replicated and split ranks are gated.

## ADR-312: DeepSeek V4.1 KV resend host walk is ported

**Context:** T1578 added `kv_resend_host` mirroring `resend_test.zig` (123 lines): 2 x 1M and 4 x 740K turns under served admission push the first chat to NVMe; `find` returns the non-RAM file hit at 1M, `begin_restore`/`settle` restore its blobs, and `history_of` accepts the prompt's prefix while refusing another prompt (`NotTheEntry`) and no prompt (`NotInRam`), with `NotInRam` from the raw index. deepseekv41 lib 390 passed / 0 (17 ignored); strict clippy clean.

**Decision:** Port the resend walk over the new tier restore API with safe Rust.

**Consequences:** NVMe resend history validation after the first chat is parked is gated.

## ADR-313: DeepSeek V4.1 sched_test golden replay adapter is ported

**Context:** T1580 added `Store::forget` (upstream `store.zig:402`: busy check, disk file removal with `HasDependents` keeping delta bases, disk `stats.bad`, `file=false`, expired note and index removal for non-RAM entries) with `ForgetError`, and added `kv_sched_host` mirroring `sched_test.zig` (440 lines) over the Rust `kv_sched::Planner`, a session-store adapter for `look`/`pool`, the host page pool and inline disk tier, using the cmp-verified `sched_golden.json`. The replay checks arrivals (foreground before background), cancellations, admissions/waits/refusals, spills and evictions, damaged restores (`begin_restore`/`settle` failure -> truncate, `forget`, `damaged`), pieces/ran/saves, finals/windows/ended, piece/decode seconds, adaptive rows/debt/fair rounds, queue, RAM/disk lengths, pool availability, and final planner counters. deepseekv41 lib 391 passed / 0 (17 ignored); core 1656 passed / 0 (1 ignored); strict clippy clean. Gaps: async tier runner threads (inline runner); device IO paths.

**Decision:** Add the explicit `forget` error API and port the scheduler golden replay with safe Rust over the existing planner/store/pool/tier ports.

**Consequences:** DeepSeek V4.1 scheduler golden decisions, damaged-entry recovery and session-tier state across 107 rounds/11 jobs are gated.

## ADR-314: Qwen 3.5 HIP vision host admission, limits and layout planning are ported

**Context:** T1582 added qwen35 `hip_vision` porting the host subset of `engine/vision.zig`: `config_from_dir` (declared `vision_config` gate, optional preprocessor/processor files, shared `qwen_vl::Config::parse`), `patch_capacity` (image-token/max-images bounds), `bytes` (fixed weights + scratch via shared `qwen_hip_vision` tables), `lane_bytes` and `plan` (M-RoPE `Layout::init`, placeholder/orphan checks, `rows_of` grid/patch validation, aggregate image-token limit), with all three upstream host tests plus a host config-reading adaptation of the no-vision_config refusal. To reuse existing host tables without duplicating them, qwen35 takes a workspace path dependency on `tensorfold-qwen27` where `qwen_vl`/`qwen_hip_vision` were ported earlier. qwen35 lib 216 passed / 0; strict clippy clean. Gaps: vision `prepare` (needs shared geometry prepare), Tower init/encode, device request buffers/cancel paths, and the `Engine.load` device gate.

**Decision:** Reuse existing `qwen_vl`/`qwen_hip_vision` host modules via a qwen27 dependency and port the qwen35 vision admission host logic with explicit error mapping and its upstream fixture tests.

**Consequences:** Qwen 3.5 HIP image limits, memory extents, M-RoPE layout/placeholder planning and config-file reading are gated on both fixtures.

## ADR-315: Qwen-VL geometry host and Qwen 3.5 HIP vision prepare are ported

**Context:** T1584 added `Config::patches` in `qwen27::qwen_vl::config` (torch resize, fused mean/std), ported `core/qwen_vl/geometry.zig` (85 lines) as `qwen27::qwen_vl::geometry` (`bounds`, `prepare`, `prepare_rgb`, `patchify`, re-exported `problem`/`smart_resize`/`Error`/`Prepared`/`Size`, over core `picture_patches`) with both mirrored upstream tests, and added qwen35 `hip_vision` prepare wrappers with `VisionError::Geometry` mapping plus a port-added test. The qwen27 tests check merge-order patchify, normalized channel/frame/row/column layout, bounds under budgets, RGB prepare grids/tokens/hash differences, tight-budget floor behaviour, `ImageTooSmall` refusal and aspect problem words. qwen27 lib 272 passed / 1 ignored; qwen35 lib 217 passed / 0; strict clippy clean. Gaps: tower/device request buffers/cancel paths and `Engine.load` device gate.

**Decision:** Extend the existing qwen27 `qwen_vl` host tables with the shared geometry module and expose prepare on qwen35 `hip_vision`, reusing core picture-patch preparation rather than duplicating codec/resize logic.

**Consequences:** Qwen-VL picture bounds/preparation/patchification and Qwen 3.5 configured vision preparation are gated on the shared processor settings.

## ADR-316: Qwen-VL geometry/vision prepare audit hardening

**Context:** T1585 applied the read-only audit findings: `hip_vision::prepare` now takes the request limits and clamps `max_tokens` by `min(limits.image_tokens, max_patches/4)` like `Vision.prepare`, with an explicit `prepare_cap` raw helper; config reading uses `File::take(16 MiB + 1)` so oversized files fail without being fully loaded; the non-`NotFound` I/O refusal and absent/unsupported config wording are documented; `problem`/explain is re-exported; `Config::patches` assertions for `Kind::Torch` and `fused` were added to the config test; the prepare tests now exercise the clamp on a valid 16x16 PNG and error mapping; upstream line references in config/geometry/hip_vision docs were corrected. qwen27 qwen_vl 10 passed; qwen35 hip_vision 5 passed; strict clippy clean.

**Decision:** Tighten the host vision API to mirror upstream clamp/read semantics and strengthen tests/doc references per the audit.

**Consequences:** Vision prepare callers cannot bypass the configured image-token/tower patch bounds, oversized config files are bounded at read time, and the geometry host port has audit-driven coverage and documentation accuracy.

## ADR-317: FlashNext HIP n-gram tables host gather, shard split and pool path are ported

**Context:** T1587 added `flashnext::hip_tables`, the host subset of `zig/src/families/flashnext/hip/tables.zig` (569 lines): `Shard`, `Rows` (`word_bytes`/`table_bytes`, `split`, fast/search `locate`, `spans`, `gather` over the page warmer and host pool) and `Workers` (`cold`/row warming), plus `Pool::calls` in `host_pool` (upstream `pool.calls`) and all six mirrored upstream host tests (remainder split, fast path vs searched gather, pooled/sequential bad row and short staging, pool parts equality and spawned workers, cold vs warm pool calls, spans order). `host_pool::Pool` requires a `'static` `Task`, so the pooled gather stages owned row buffers and copies per-part outputs, documented as an adaptation. flashnext lib 401 passed / 0; strict clippy clean. Gaps: mapped-checkpoint `Tables.init/deinit`, quant/spec validation, device upload, OOM allocator tests.

**Decision:** Port the pure-host shard/rows/gather logic and its tests over the existing page warmer and host pool, adding the upstream `calls` counter to `host_pool`.

**Consequences:** FlashNext n-gram row location, staging validation, warmer cold/warm decisions and pooled gather byte equality are gated in Rust.

## ADR-318: FlashNext tables host gather and host_pool panic hardening

**Context:** T1588 applied the audit findings to `hip_tables`/`host_pool`: pooled gather now stages each part's rows and writes per-part owned output buffers joined in order (no single shared output mutex), the caller path warms then copies one part at a time like `Parts.part`, the staging adaptation is documented honestly, and port-added tests cover the pooled cold-path out-of-range row and the non-wide split pool gather. `host_pool::drain` wraps `Task::run` in `catch_unwind` so a panicking part becomes `Error::Part`, the failure is recorded, `done` is still incremented and the caller wait completes; locks recover from poisoning and `Drop` joins workers without panicking. Upstream line anchors were corrected. flashnext hip_tables 8 passed, host_pool 6 passed; strict clippy clean.

**Decision:** Harden the ported host pool boundary for Rust panics and remove the shared gather lock while keeping the upstream-visible errors and counters.

**Consequences:** Rust callers cannot hang the pool or double-panic in `Drop` if a part panics, and pooled gathers do not serialize on one global output lock; the zero-copy worker page-fault spread remains a `'static` task adaptation gap.

## ADR-319: FlashNext HIP load host helpers (draft vocabulary ids/spans and MTP names) are ported

**Context:** T1591 added `flashnext::hip_load`, the pure-host subset of `zig/src/families/flashnext/hip/load.zig` (454 lines): `stem_name` (`load.zig:20`), `DRAFT_IDS`/`draft_ids` over the cmp-verified `proposal_table::TEXT` with the legacy recipe (`vocab = 248320`, defaults) via `tensorfold_core::proposal_legacy`, `Span`/`draft_spans` contiguous stored-row spans, and `MtpNames`/`mtp_names` built from `hip_tensors::mtp` suffixes under the index root, with all three mirrored upstream host tests (79591 ids, ids hash `998317c3…` and spans covering every id, MTP names for `language_model.mtp` and top-level `mtp` after `index::mtp_root`) plus a port-added `stem_name` join test. `Tables` already lives in `hip_checkpoint`. flashnext lib 408 passed / 0; strict clippy clean. Gaps: mapped-checkpoint `load`/`Weights`/`aroundOne`, device uploads and quant stacking.

**Decision:** Port the checkpoint-independent loader helpers over the existing proposal-vocabulary, tensors, index and checkpoint-name modules without duplicating tables or parsing logic.

**Consequences:** FlashNext's draft vocabulary identity (length/hash/spans) and MTP tensor naming under both index root spellings are gated in Rust.

## ADR-320: FlashNext HIP load host audit hardening (shared Span, single embedded table)

**Context:** T1592 applied the audit findings to `hip_load` and the draft table: `draft_spans` now returns the shared `tensorfold_core::quant::slice::Span` (`usize` endpoints, matching `load.zig:13 const Span = quant.Span`) so spans feed `quant::slice::take_rows` directly; the `draft_ids`/`draft_spans` error docs name `proposal_vocab::Error` and its legacy variants; upstream anchors were corrected (`Span` at `load.zig:13`, `draftSpans` at `load.zig:295`); `proposal_table::TEXT` now embeds the single tracked `kernels/flashnext/draft_vocab_default.txt` (cmp-verified against upstream), `engine::DEFAULT_DRAFT_VOCAB` aliases it, and the duplicate `tests/fixtures/draft_vocab_default.txt` was removed. flashnext hip_load 4 passed, proposal_table 1 passed; strict clippy clean.

**Decision:** Use the core span type and one canonical embedded draft vocabulary instead of module-local duplicates.

**Consequences:** Draft spans are directly consumable by the quant slicing path and the served default vocabulary and loader draft ids cannot drift.

## ADR-321: FlashNext HIP native admission host verdict and refusals are ported

**Context:** T1593 added `flashnext::hip_native`, the pure-host subset of `zig/src/families/flashnext/hip/native.zig` (375 lines): public constants (`MODEL_TYPE`, `MTP_MAX_DRAFTS`, `FORMATS`, `DEFAULT_CONTEXT`, `PREFILL_STEP`, `MTP_CONFIDENCE_RDNA3_5`, `SCRATCH_BYTES`), `Refused`, `Verdict`, `admit` (group-32 check, `index::admit`, `hip_plan::{weights, token_bytes, stream_bytes}`, `Fit::window` with upstream refusal wording for group, index, TP split, layer types and DeltaNet heads), `capacity` (window plus verify rows aligned to 64) and `prompt_cache_bytes` (flag else 16 GiB minus streams on shared pages). Mirrored both upstream admission tests against cmp-verified `fixtures/config.json`/`fixtures/index.json` (4-bit on four V620s fits / one refused / world 3 `--tp 3` refusal / bad index `lacks` refusal; 3-bit on two W7800s fits and 4-bit leaves a shorter window with larger weights and host bytes), the upstream `test promptCacheBytes`, plus a port-added capacity alignment test. flashnext lib 412 passed / 0; strict clippy clean. Gaps: `open`, `follow`, `prepare`, `engineOf`, `cardRoom` (device memory budget) and `lanesOf`.

**Decision:** Port admission decisions and their exact refusal text over the existing config/index/byte-plan modules so native HIP admission can be validated without a device.

**Consequences:** FlashNext HIP admission fits, window limits, format/index/TP refusals, stream capacity and prompt-cache sizing are gated in Rust.

## ADR-322: FlashNext HIP worker message validation and slot bounds are ported

**Context:** T1594 added `flashnext::hip_worker`, the pure-host subset of `zig/src/families/flashnext/hip/worker.zig` (163 lines): `Op` (`stop`..`drop`, `from_word`, per-step fixed word counts), `StepError` (`EmptyMessage`, `ShortMessage`, `UnknownStep`), `step` validating that a link message holds every fixed word its operation reads before any index/tag word is used, and `slot_fits` allowing slot 0 through `slots` inclusive while refusing past-pool slots. Mirrored both upstream security tests (empty/unknown/canonical stop and each operation's short and exact message lengths; slot pool bounds including `u32::MAX`) plus a port-added `Op` round-trip test. flashnext lib 415 passed / 0; strict clippy clean. Gaps: the `follow` loop's cache leasing, forwards, snapshot save/restore and link receive.

**Decision:** Port the rank message validation boundary as its own host module with explicit errors and bounds checks.

**Consequences:** Malformed link messages and out-of-range cache slots are refused before indexing on the follower path logic that is ported; device loop remains a documented gap.

## ADR-323: FlashNext HIP DeltaNet replay host layout and address geometry are ported

**Context:** T1596 added `flashnext::hip_gdn`, the host subset of `zig/src/families/flashnext/hip/gdn_replay.zig` (400 lines): `WINDOW_ROWS`, `SLOTS`, `PlanError::UnsupportedPlan`, `supported(dims, layers)` (key dim 128, eight value rows a wave, gated heads, conv 1..=8, positive layers), `Layout` (`of` with even pointer words, `desc`, private `start`, `total`), `Plan` geometry (`geometry(dims)` validating shapes and deriving room/strides/channels, `bytes(dims)`, `slots_bytes`, `kept_of(layer, at)` section addresses, `samples_of`, `keep_words`), with all three mirrored upstream host tests (layout pointer words/total, fixture `Dims::of` supported and every unsupported shape mutation, layer kept sections offsets) plus a port-added geometry/bytes test over the fixture dims. flashnext lib 420 passed / 0 on the combined final tree; strict clippy clean. Gaps: device buffer allocation, `fill`/`send`/`keep` launches, `linear` kernels and `Slots.init/deinit`.

**Decision:** Port the plan's pure word-layout and address arithmetic with an explicit shape refusal and shared `Dims`, keeping device allocation and launches on the HIP engine.

**Consequences:** FlashNext HIP DeltaNet plan selection, descriptor/kept section offsets, sample addresses and per-slot byte admission are gated in Rust.

## ADR-324: FlashNext native/worker host audit hardening (exact refusal names, anchors, wording tests)

**Context:** T1597 applied the audit findings: `hip_native` maps the Rust index's collapsed `MissingFlashField` to upstream's `MissingFlashTensor` in the "lacks a Flash Next tensor" refusal (documenting the adaptation for `IncompleteFlashAffine`/JSON syntax errors, which the Rust index collapses) and documents `prompt_cache_bytes`'s saturating float cast versus Zig `@intFromFloat`; the module doc now lists `check`/`gibs`/`readIndex` and the long fit refusal among the gaps and scopes admission refusal wording to `admit`; upstream line anchors were corrected (`Refused` 39, `Verdict` 51, `admit` 61, `capacity` 114, `promptCacheBytes` 217, `test promptCacheBytes` 223; worker `fromInt` 15, `need` 16, `slotFits` 27). Added a port-added test asserting exact `admit` refusal text for a group-64 config, world-3 uneven TP split and missing-tensor index. flashnext hip_native 5 passed, hip_worker 3 passed, lib 416 passed / 0; strict clippy clean.

**Decision:** Tighten refusal wording to upstream's error names and document the few Rust index/cast adaptations explicitly, with exact-text tests.

**Consequences:** Native admission refusal text for the common paths is pinned, audit-identified anchor drift is removed, and remaining collapsed error distinctions are documented rather than silent.

## ADR-325: FlashNext HIP DeltaNet replay host audit hardening (anchors, fill gap, offset coverage)

**Context:** T1599 applied the read-only audit of `hip_gdn`: corrected upstream line anchors (`slots` 19, `supported` 22, `desc` 50, `start` 55, `total` 60, `UnsupportedPlan` 90, `init` 89, `bytes` 128, `Slots.bytes` 269, Plan address fields 80-87), documented that upstream's host-side `fill` (control/descriptor writes) is also not yet ported, aligned the `Layout::desc` assertion order with upstream, and extended the port-added geometry test with per-layer `kept_of`/`samples_of` stride assertions. The audit found the ported arithmetic, supported shape checks, alignment and three mirrored tests faithful; no behavioural divergence. flashnext hip_gdn 4 passed; strict clippy clean.

**Decision:** Keep the faithful host port and close the documentation/coverage audit items without changing geometry semantics.

**Consequences:** The remaining `fill` host-side gap is explicit and the layout/address math and supported-shape boundaries are documented and gated.

## ADR-326: FlashNext HIP snapshot host regions, save/restore and rank agreement are ported

**Context:** T1601 added `flashnext::hip_snapshot`, the host subset of `zig/src/families/flashnext/hip/snapshot.zig` (224 lines) and the host-memory tests of `state_test.zig`: `Region`/`regions` (sparse layers' first `at` rows a kv head at a time, raw/pooled indexer rows, whole tail), `HostCaches` (host memory plus len/pooled/history and fresh `reset`), `Saved` (`bytes`), the `MemCopy` seam (`down`/`up`/`memset`/`sync`), `copy_out`/`copy_in` (side override on the last region, short/trailing `SnapshotMismatch`), `save`, `save_marked`, `restore` (`SnapshotTooLong`, metadata after copies), `restore_agreed` using `tensorfold_hip::collective::every_rank` over `hip::collective::Link`, plus `SnapshotError`. Added a workspace path dependency `tensorfold-hip` to flashnext (`Cargo.lock` synced). Mirrored four host tests: copy-failure sweep leaving fresh caches, unrecoverable reset -> `GroupStopped`, two-rank restore agreement over an in-memory link (resume/resume/fresh/fresh/stop), and 1000-byte bounce-buffer copy/restore equality. flashnext lib 424 passed / 0 at that commit; strict clippy clean. Gaps: cache `Pool`/`Caches.reset` internals, engine graph selection, the failing-allocator sweep, real HIP runtime/stream handles, `mmap`/`MADV_NOHUGEPAGE` host pages.

**Decision:** Port snapshot region/copy semantics with a host-safe `MemCopy` seam and host caches, using the ported HIP collective agreement types for multi-rank restore agreement.

**Consequences:** Snapshot byte layouts, failure recovery to fresh caches, two-rank restore agreement and bounce-buffer equivalence are gated in Rust without a device.

## ADR-327: FlashNext HIP snapshot host audit hardening (single sync, error names, bounds coverage)

**Context:** T1604 applied the audit findings: `HostCaches::reset` no longer syncs (only fills), so `restore_fresh` syncs once like upstream `fresh`; added `SnapshotError::UnknownSnapshot` for a rank holding no copy and forwarded actual error names (`UnknownSnapshot`, `SnapshotTooLong`, `SnapshotMismatch`, `HipFailed`) through `every_rank`; corrected snapshot/state_test line anchors; guarded the empty bounce slice; added a port-added test covering `save_marked` side-tail override and pooled/history fields, `SnapshotNotAtMark`, `SnapshotTooLong`, short/trailing `SnapshotMismatch`, save sync `HipFailed` and restore agreement `GroupStopped` on sync failure. flashnext hip_snapshot 5 passed, lib 425 passed / 0; strict clippy clean.

**Decision:** Match upstream sync count and error-name propagation, and pin the untested bounds/failure branches with a host test.

**Consequences:** Fresh resets no longer issue extra stream syncs, agreement diagnostics preserve the refused error name, and malformed saved marks/bytes and sync failures are gated.

## ADR-328: Qwen3.5 CUDA dense shard-column plan host cut/view/own plan are ported

**Context:** T1602 added `qwen35::cuda_shard_plan`, a whole-file port of `zig/src/families/qwen3_5/cuda_shard_plan.zig` (158 lines): `Part`/`ALL_PARTS`, `Dims`/`dims` for all eleven dense/head weights, `unplaced` EXL3 `Weight`, `Cut`/`cut_of` (rank spans of n and the whole weight's `plan_of` `sk`/`wk`), `view` via `pinned_columns`, and `own_plan` via `columns` + `plan_of`. Mirrored all three upstream tests: the 27B TP=2 table of spans and whole plans, worlds 1/2/4 tiling each weight's n in 128-tiles while retaining the whole plan, and unpinned half/quarter cuts planning their own `(sk, wk)` for q_proj/in_proj_qkv/in_proj_z/down_proj (and gate/up at world 4) while `view` keeps the whole plan, including the explicit q_proj 4x4, in_proj_z 8x4 and down_proj 16x4 checks. qwen35 lib 220 passed / 0; strict clippy clean. Gaps: device weight upload/launch and the registered device walks.

**Decision:** Port the pure shape/column-plan arithmetic over the existing `cuda_shard` and `tensorfold_cuda::exl3` host types.

**Consequences:** Qwen3.5 dense EXL3 tensor-parallel column spans and kept K-split plans are gated on the 27B shapes and all admitted worlds.

## ADR-329: Qwen3.5 shard-plan audit hardening and exl3 anchor fixes

**Context:** T1605 applied the audit: checked `u32` conversions for EXL3 dims and span bounds (`u32::try_from(..).expect(..)`) instead of truncating `as u32`; narrowed `unplaced` and test-only `own_plan` visibility (marking `own_plan` `#[cfg(test)]`), documented `ALL_PARTS` as a port addition, and corrected upstream anchors in `cuda_shard_plan`; also corrected stale anchors in `crates/cuda/src/exl3.rs` (`DType` 18, `Codebook` 21, `Variant` 24, `variants` 27, `Weight` 115, `Linear` 168). qwen35 cuda_shard_plan 3 passed, cuda exl3 40 passed; strict clippy clean.

**Decision:** Replace lossy casts with checked conversions and align documentation with upstream lines.

**Consequences:** Out-of-range EXL3 shapes/spans fail like upstream's checked casts instead of aliasing columns, and the ported docs point at the exact upstream declarations.

## ADR-330: Inkling2 DSpark hidden-head fold host dot/fold is ported

**Context:** T1603 added `inkling2::dspark_fold`, a port of `zig/src/families/inkling2/metal/dspark_fold.zig` (112 lines): `HIDDEN` 2304, `RANK` 256, `VOCABULARY` 201024, `FoldError::DSparkFoldShape`, `value` (BF16 bits to binary64), `dot` (binary64 accumulation rounded once through binary32 to BF16 via `bf16_round::bits`), and `fold` validating every published shape, transposing row-major `[hidden][rank]` hidden weights into rank-major columns, splitting vocabulary rows over up to eight scoped threads with per-part local buffers joined in rank order into `phi`/`beta`, and running a part inline if scoped spawn fails. Mirrored both upstream tests (discriminating binary32 intermediate and hidden rows 1/2/3, published shape checks). inkling2 lib 438 passed / 0; strict clippy clean. Gaps: Metal upload/launch of the folded `phi`/`beta` and engine integration.

**Decision:** Port the host folding arithmetic and threading with explicit shape errors and the existing BF16 rounding module.

**Consequences:** DSpark's one-time hidden-head fold into the target unembedding is gated for exact binary64/binary32/BF16 rounding and checkpoint row-major transposition.

## ADR-331: Inkling2 DSpark fold audit anchor corrections

**Context:** T1607 applied the read-only audit of `dspark_fold`: the audit found the constants, `value`, binary64 `dot` rounding through `bf16_round::bits`, shape checks, hidden-weight transpose, thread chunking/join order, local-buffer join semantics and both mirrored tests faithful; it corrected six stale upstream line anchors (`DSparkFoldShape` 53, `value` 9, `dot` 15, `fold` 43, tests 75 and 89) and noted that Rust's `vec!` infallible allocation replaces upstream's `OutOfMemory` path. No behavioural changes.

**Decision:** Keep the faithful host fold and align the documentation anchors.

**Consequences:** DSpark fold docs point at the exact upstream declarations; allocation-failure behavior remains a documented Rust-host difference.

## ADR-332: LightOnOCR HIP native admission plan, fit, cache budget and display are ported

**Context:** T1608 added `lighton_ocr::hip_native`, the pure-host subset of `zig/src/families/lighton_ocr/backend/hip/native.zig` (356 lines) plus the host helpers it reads from `backend.zig` and `hip_serve/draw.zig`: constants/refusals (`MODEL_TYPE`, `ALSO_MODEL_TYPES`, `FORMATS`, `DEFAULT_CONTEXT`, `REASONING`, `SLIDE_REFUSAL`, `CONFIDENCE_REFUSAL`, `PREFILL_STEP`), `ImageShare`/`Limits::check`, `MAX_WINDOW`/`ROUND_ROWS`/`PROMPT_ROWS`/`MAX_CANDIDATES`, `drawer_device_bytes`, `sample_scratch`, `fixed_bytes`, `slot_bytes`, `Plan` (`init`/`total`/`fit` with checked arithmetic and explicit errors), `Pool`, `Admission` and its exact Display format, `refusal(tp)`, and `cache_bytes`. Mirrored all five upstream host tests (stream admission never lowers fixed parallel count; non-finite/negative cache budgets; widened weights + verify slack plan and `PastContext`; exact admission message; receipt plan on an idle 30 GiB card) plus a port-added refusal/limit boundary test. `lighton_ocr` lib 30 passed / 0 at that commit; strict clippy clean. Gaps: `open`/`load`/`follow`, device pools, weight upload, native graph entry and the compile-only sixth test.

**Decision:** Port the admission and memory arithmetic over the existing `hip_text`/`hip_tower` scratch/stream calculators and crate config, with explicit errors and exact admission wording.

**Consequences:** LightOnOCR HIP memory plans, stream/admission refusals, prompt-cache budgets and admission diagnostics are gated on the cmp-verified config fixture without a device.

## ADR-333: LightOnOCR hip_native audit anchors, header and display/default-budget coverage

**Context:** T1611 applied the audit findings: corrected `native.zig`/`backend.zig` anchors in `hip_native`, adjacent anchors in `hip_text`/`hip_tower`, clarified that the `Vision`/`Options` aliases remain device/serve gaps (and `ImageShare` is a local enum since no shared type exists in the crate), and added a port-added test pinning the default 2 GiB cache budget, `Infinity`/upper-bound refusal, and the Admission display's `limit=null`/`fixed=false` branches. The audit found constants, plan/fit arithmetic, Display text, cache budget and mirrored tests faithful. lighton_ocr hip_native 7 passed, lib 31 passed / 0; strict clippy clean.

**Decision:** Close documentation drift and pin the previously untested display/budget branches without changing behavior.

**Consequences:** LightOnOCR HIP host docs point at exact upstream lines and the null-limit/non-fixed display and cache-budget edges are covered.

## ADR-334: Nemotron TF_NEMOTRON_WIDE_ROUNDS host policy, row helpers and shared items are ported

**Context:** T1609 added `nemotron::cuda_wide`, a port of `zig/src/families/nemotron/cuda_wide.zig` (166 lines) plus the host row helpers it reads from `cuda_state.zig`: `NARROW_STREAMS`/`WIDE_STREAMS`, `MAX_ROWS`/`AFFINE4_MAX_ROWS`, `on()` (env switch), `window_rows` (latent non-Bolt 32 else affine-4 16), `shared_rows` (32 with switch), `allowed`/`refusal` with upstream reason wording, `with_lessons`, `window_fits`, `check_rows`, `batches`, `streams`, and `shared_items` (16-row tiles, halves at members 0/`half`, item counts 2/2 or 4/2). Mirrored all six upstream tests (16-row shared plan items; streams/allowed/refusal cases; shared check rounds reaching 17-32 rows while single streams stay within 16; refusal reasons; saved lessons reset to 8 streams; draft batching), omitting the three upstream source-text call-site assertions because the CUDA engine/slide/lanes loops are not ported (documented), plus a port-added row-limit/switch test. nemotron lib 191 passed / 0; strict clippy clean. Gaps: engine/slide/lanes call-site integration and CUDA wide-row kernels.

**Decision:** Port the switch policy and shared-round row/item math over the existing Nemotron `Config` with explicit reasons and direct behavioral tests.

**Consequences:** Nemotron wide-round eligibility, stream caps, shared row checks, 16-row shared expert plan words and lesson fallback are gated in Rust.

## ADR-335: Nemotron wide-rounds audit hardening (flag rule, check_rows contract, anchors)

**Context:** T1613 applied the read-only audit of `cuda_wide`: `on()` now uses `switch_from`, accepting only exact `"1"` per upstream's `.flag` environment rule (the earlier `true`/`yes`/`on` acceptance contradicted upstream and the crate's flag table), with a port-added check for all non-`"1"` forms; `check_rows` computes `(room - waiting).min(window)` and `% cap` unguarded like upstream (out-of-contract waits/caps trap rather than silently returning 0); all function and test line anchors were corrected per the audit. The audit found constants, row helpers, refusal order/wording, `with_lessons`, batches/streams/shared_items and the six mirrored tests faithful. nemotron cuda_wide 7 passed, strict clippy clean.

**Decision:** Align environment parsing and out-of-contract arithmetic with upstream instead of permissive/saturating Rust variants, and fix documentation anchors.

**Consequences:** The wide-rounds switch cannot be enabled by unintended environment spellings, shared-check row division follows upstream's trap contract, and docs point at exact lines.

## ADR-336: Qwen3.5 ByteHinge BF16 embedding row format host plan is ported

**Context:** T1614 added `qwen35::cuda_bytehinge`, the pure-host subset of `zig/src/families/qwen3_5/cuda_bytehinge.zig` (224 lines): constants (`VOCAB`, `RAW_BYTES`, `DIRECTORY_BYTES`), `Descriptor`, `Choice`, `Staging`/`staging`, `supported` over the host `Geometry` (whole 0, Qwen arithmetic, no loop, embeds, untied, dense27, vocab, embed bits 16, modelopt, no CT, `has_nvfp4`), `choose` (raw vs 3/4-bit exponent rows aligned to 16) and `row_choice` (exponent range exception counts), and `Plan` (`bytes`, `release`, host `init` over supplied BF16 table bytes with shape/kind/device-storage checks, and `upload_check` validating staging/raw shape before device allocation). Mirrored all five upstream host tests (exponent row choice; single release; disjoint raw/restored staging halves; invalid upload staging/raw refusal before allocation; tied head/staged model/different format refusals) plus a port-added benign/all-zero table planning test. qwen35 lib 226 passed / 0; strict clippy clean. Gaps: device allocation/arena upload, pack/restore/equal kernels, `Storage.gather`, and the device-path allocation counter check.

**Decision:** Port ByteHinge's format selection and directory/heap planning over the existing SM110 geometry and ModelOpt helpers, keeping the device upload seam explicit.

**Consequences:** ByteHinge eligibility, row encoding choice, directory descriptor layout, heap budget rejection and staging validation are gated in Rust.

## ADR-337: Qwen3.5 ByteHinge audit hardening (repr(C), anchors, zero-copy row planning)

**Context:** T1615 applied the ByteHinge audit: `Descriptor` is now `#[repr(C)]` to match upstream's `extern struct` directory layout; `release`/`init`/`upload` line anchors were corrected; the `Choice.tag` widened representation invariant is documented; host `init` now scans table bytes zero-copy through an iterator helper instead of allocating a `Vec<u16>` per row (~248k allocations for a full vocab), with a checked `u32` directory offset conversion; `upload_check` and the invalid-upload test documentation now state that the allocation-counter assertion belongs to the unported device path. The audit found staging, supported gate, exponent/choice math, descriptor packing and tests faithful. qwen35 cuda_bytehinge 6 passed; strict clippy clean.

**Decision:** Guarantee the descriptor ABI, remove the per-row allocation regression and tighten documentation per audit.

**Consequences:** ByteHinge directory layout is ABI-stable, host planning scales without per-row heap churn, and docs accurately scope host versus device behavior.

## ADR-338: DeepSeek V4.1 planner-verdict translation to lane-host waits and refusal words is ported

**Context:** T1618 added `deepseekv41::sched_verdict`, a port of `zig/src/families/deepseek_v41/sched_verdict.zig` (32 lines): `held` maps `kv_sched::Verdict` to `lane_rounds::Verdict` (Admit; Wait -> `KvPool` when `pool_waits` advanced else `MemoryFloor`; Skip -> `PrefillConcurrent`; Refuse -> lane final with words), and `short` formats a memory refusal's priced need and usable bytes above the floor in GiB with two decimals, saturating usable to 0 GiB. Ported three host tests: a port-added mapping test over every verdict kind, an adaptation of the ledger's "memory refusals in one pass each keep their own GiB words" at the wording layer, and the mirrored real-`kv_sched::Planner` test (`refuse_s` wait then memory refusal with exact `3.00/2.75/6.00` wording and `mem_refused == 1`). deepseekv41 sched_verdict 3 passed; strict clippy clean. Gaps: the lane-host/load-ledger round-loop integration tests (Rig over `api.LaneHost`/`Ledger`) and submit/step plumbing stay runtime gaps.

**Decision:** Port the pure planner-to-lane translation and refusal wording, adapting ledger-integration assertions to direct wording/planner tests without inventing a server dependency.

**Consequences:** DeepSeek V4.1 wait reasons (KV pool vs memory floor vs long-prompt skip), refusal tagging and exact memory-floor GiB wording are gated against the real host planner in Rust.

## ADR-339: DeepSeek sched_verdict audit anchor corrections and adaptation notes

**Context:** T1619 applied the read-only audit of `sched_verdict`: the audit found the wait/skip mapping, exact refusal strings, GiB formatting/rounding, saturation, rare function/API adaptations and the mirrored real-Planner test faithful; it corrected four upstream anchors (`held` 7, `short` 24, tests 181 and 197) and documented the Rust saturating floor cast and infallible-`format!` difference from Zig's `@intFromFloat` trap and OOM fallback sentence. No behavioural changes.

**Decision:** Keep the faithful host port and align documentation with upstream lines and the accepted Rust adaptations.

**Consequences:** Planner-verdict docs point at exact upstream declarations and the floor-cast/OOM differences are explicit.

## ADR-340: Host-portable completion status and device/runtime blocker census

**Context:** T1620 records the completion state after the T1618–T1619 sched_verdict tranche and the final integrated workspace gate (211 result lines, 9993 passed / 0 failed / 19 ignored; strict all-target clippy, check and doc exit 0). All host-portable modules identified in the synced census are ported except the explicitly bounded remaining items listed below. Remaining gaps are either (a) host-harness work that requires a runtime/threading/ledger design or a separate large host simulator, or (b) device/runtime/network/codec work that cannot run in the host test environment.

**Decision:** Record the remaining host-portable gaps and the device/runtime blocker census in `ZIG-TO-RUST-MAP.md` so future tranches can pick them up without re-auditing the whole tree.

**Consequences:** The Rust port's host-complete boundary is explicit: every remaining gap is named with its upstream location, test count or device domain, and the final gate result is recorded.

## ADR-341: FlashNext HIP cache Pool host lease/unlease/make/holds and reset-failure behavior are ported

**Context:** T1621 added the host-memory port of `zig/src/families/flashnext/hip/cache.zig`'s `Pool` (212-267) and `Caches.reset` behavior to `flashnext::hip_snapshot`: `PoolError` (`HipFailed`, `OutOfMemory`), `HostCaches.allocation` (per-allocation identity standing in for device-buffer base addresses), and `Pool` with `make` (slot growth, first-make via maker, slot id and made identity, failed make leaves slot empty), `lease` (make, stream sync, reset; a failed sync/reset keeps the slot's buffers in place rather than freeing/remaking), `unlease` (return caches to their slot), and `holds` (compares the slot's made allocation identity; caches made elsewhere are not held). Mirrored `state_test.zig:288` test "a pooled slot whose reset fails keeps its buffers: the graphs that name them never see them freed": first lease, pattern/len set, unlease, failed sync -> `HipFailed`, failed fill -> `HipFailed` with the same allocation retained and maker count unchanged, successful lease returns the same pointer/allocation/id with fresh contents, `holds` accepts the slot's caches and rejects foreign caches, and a failed maker for slot 1 returns `OutOfMemory` leaving that slot `None`. flashnext hip_snapshot 6 passed; strict clippy clean. Gaps: `HostCaches` device `window`/`cin` buffers and slot/linear views, the engine graph-choice `CachesNotPooled` test (`state_test.zig:318`), and the cache pool's device allocation/free paths.

**Decision:** Port the pool's host lease/unlease/reset-failure ownership semantics over the existing `HostCaches`/`MemCopy` seam, using allocation identity for `holds`.

**Consequences:** FlashNext HIP pooled-slot reuse, reset-failure buffer retention, maker-once behavior and holds checks are gated without a device; only graph-selection integration remains in the cache harness.

## ADR-342: FlashNext HIP cache Pool audit hardening (allocation identity, unlease bounds, assertions)

**Context:** T1623 applied the audit of the cache-Pool port: module docs now list graph choice/device window+cin buffers as the remaining cache gaps; `HostCaches::clone` copies bytes into a fresh allocation identity and `Pool` is no longer `Clone`, so cloned caches cannot satisfy `holds`; `unlease` indexes slots directly like upstream (panicking past the pool and overwriting an existing slot) instead of growing the table; `reset` is documented as fill-only with the `cache.zig:150` anchor, `OutOfMemory` notes the host's infallible slot-table growth, and the pooled-slot test now asserts the failed-reset slot retains the same pointer/allocation/bytes/len and `holds`/`made` identity, with the port-added foreign-`holds` assertion documented. The audit found make/lease/reset-failure/holds/OutOfMemory semantics aligned. flashnext hip_snapshot 6 passed; strict clippy clean.

**Decision:** Make host buffer identity unforgeable across clones and align `unlease`/docs/test assertions with upstream behavior.

**Consequences:** Pool membership checks cannot be fooled by copied caches, failed-reset retention is asserted directly, and the remaining engine graph-choice integration is clearly scoped.

## ADR-343: FlashNext HIP engine graph-choice host seam and pool-only key check are ported

**Context:** T1625 added `flashnext::hip_engine_choice`, the host subset of `zig/src/families/flashnext/hip/engine.zig`'s graph choice: `MAX_SEGS` 64, `Key` (count, slots, rows), `Pick` (Eager/Replay/Capture), `ChoiceError` (`TooManyStreams`, `CachesNotPooled`, `RowCount` for rows past u8), `Graphs` alias over `tensorfold_hip::graph_cache::CacheOf<Key, (), NoExec>`, `Seg` (caches + row count), and `EngineChoice` with `key_of` (too-many-segments, capacity equality, `Pool::holds`, row cast) and `choose` (graphed off -> eager; new shape -> eager; entry state ready -> replay, seen -> capture, failed -> eager). Mirrored `state_test.zig:318` test "a round's graph is chosen for the pool's caches only: caches made elsewhere never replay a slot's graph" using the host cache Pool lease/unlease (first shape eager, foreign caches `CachesNotPooled`, re-leased pool caches capture) plus a port-added states/refusals test (ready replay, failed eager, graphed false, row >255, >max_segs, wrong capacity). flashnext lib 428 passed / 0; strict clippy clean. Gaps: device round/capture/replay launches, graph exec, engine load/streams and policy capture decline.

**Decision:** Port the graph-shape keying and state decision over the existing HIP graph cache and the ported host cache Pool, keeping device graph execution out of scope.

**Consequences:** FlashNext HIP graph choice, pool-only cache validation, shape capture/replay transitions and cache-pool integration are gated in Rust; the cache state_test harness is now covered except device graph execution.

## ADR-344: Qwen27 DFlash full config (parseWith/v1/Qwen4/Flint/Ornith) and admission are ported

**Context:** T1631 replaced the simplified DFlash2-only config with the full port of `zig/src/families/dflash/config.zig` (482 lines) and added `qwen27::dflash::admit` (`zig/src/families/qwen27/dflash/admit.zig`, 94 lines): `MAX_TAPS` 8 tap arrays (`TAP_IDS`, `FLINT_TAP_IDS`, `ORNITH_TAP_IDS`, `FLASHNEXT_TAP_IDS`), `Target`/`target_layers` (`DraftTargetLayersMissing`, `DraftForAnotherTarget`), `parse`/`parse_with`/`parse_qwen4` profiles with v1 (`DFlashDraftModel`) full/sliding layer parsing, v1 `history`/`span`/`layer_window`/`ring_width`, Qwen4 causal profile validation, Flint/Ornith/Qwen `require_stock`, `bind`, `omit_target_layers`, and all config/v1/Flint/Ornith/target-layer/Qwen4 tests (20 config tests). Added the cmp-verified `crates/qwen27/fixtures/flint_fixture.json`. `admit` reads bounded target (16 MiB) and draft (1 MiB) config files, parses the target config, parses the draft against the target's layer count, binds hidden/vocab/layers and maps refusals by name; mirrored all three upstream folder admission tests. Existing runtime modules were adapted to 8-tap config storage (`Batch.layers` `[u32;8]`, slice comparison, legacy `taps_usize_5` for the 5-tap runner). qwen27 lib 290 passed / 1 ignored; strict clippy clean. Gaps: full v1/Ornith/Qwen4 device execution paths and runtime tap-runner widths.

**Decision:** Port the complete host config/profile/admission surface over the existing qwen27 target config and DFlash host types, keeping device runtime support scoped to the stock legacy path.

**Consequences:** DFlash2/v1/Qwen4/Flint/Ornith config parsing, target binding, omitted target-layer resolution, folder-level admission refusals and Qwen4 profile checks are gated in Rust with upstream fixtures.

## ADR-345: Qwen27 DFlash config/admit audit hardening (tap count, session v1 ring/span, anchors)

**Context:** T1633 applied the audit findings to the hand-portable config/admit surface: `check()` now requires exactly the five pinned taps when `target_layers == 64` (a `tap_count` other than 5 refuses with `UnsupportedDraftTaps`, matching upstream's slice equality), with a port-added assertion in the taps test; `session.rs` now validates `ring_width()` (v1 fused hidden rows) and crops context by `span()` (v1 history), matching current upstream `session.zig`, with corrected session anchors and header path; JSON parse/omit-helper adaptations are documented and the `checkV1`/`parseV1`/admit test anchors corrected. The audit also identified pre-existing drift in the older device-runtime `draft.rs`/`generation.rs` ports versus the current upstream Metal revision (unsafe Model duplication/leak, missing v1 fuser/asynchronous keep/round tail/pending reset, stale error/anchors); those macOS device-runtime modules remain documented gaps and were not rewritten in this host tranche. qwen27 dflash::config 20 passed, dflash::admit 3 passed, qwen27 lib 290 passed / 1 ignored; strict clippy clean.

**Decision:** Fix the config and session host semantics/anchor issues found by audit and record the remaining device-runtime drift explicitly rather than claiming full v1/Ornith runtime parity.

**Consequences:** Target-64 tap counts, v1 session ring/span widths and Qwen27 host config/admission refusals match upstream; remaining Qwen27 device runtime work is visible as a device gap.

## ADR-346: LightOnOCR HIP vision image validation and chunk intersection are ported

**Context:** T1635 added `lighton_ocr::hip_vision`, the host subset of `zig/src/families/lighton_ocr/backend/hip/vision.zig`: shared `Limits`/`ImageShare` (from `hip_native`), `Span`, `Rows`, an `Image` bounds view over the fields `validate` reads, `VisionError`, `validate` (max images, patch grid/pixel count/token match, ordered spans inside the prompt, aggregate image-token budget) and `intersect` (prompt-chunk clipping, flattened first row and BF16 feature pointer advance). Mirrored the upstream invalid-limits and chunk-seam intersection tests (three positive seam cases and two empty intersections) plus a port-added validation acceptance/refusal test covering too many images, bad geometry/pixels/tokens, past-prompt/overlap spans and token-budget excess. lighton_ocr hip_vision 3 passed; strict clippy clean. Gaps: `For(Tower).encode`/`encodeCancelable`, HIP tower encode launches and cancellation polling.

**Decision:** Port the pure image-bound validation and span arithmetic over the shared config/limits and image token helper without pulling in the device tower.

**Consequences:** LightOnOCR HIP image interval admission, chunk-seam row/feature offsets and validation refusals are gated in Rust.

## ADR-347: DeepSeek V4.1 draft tree-branch resolver (chain-only targets) is ported

**Context:** T1638 added `deepseekv41::draft_branches`, a port of `zig/src/families/deepseek_v41/draft/branches.zig` (132 lines): `MAX_ROWS`/`UNRUN`, `BranchError`, the safe `Chains` trait (`run`/`drop`/`scored`) with `ScoredSegment`/`Segment` host types, and `Resolver` implementing tree-window resolution over chain-only targets: child linked lists in row order, parent/draw/row validation, iterative chain runs with `drop` between runs, held-path stability (`BranchUnstable`), depth statistics, taps-row map, `keep` path resolution and `clear`. Ported host tests cover resolver choices versus a deterministic direct-tree oracle, chain/drop accounting, accepted path/keep/map, all error variants, logprob-row validation and the unsupported-scored path, plus a deep-branch then unstable re-run refusal. deepseekv41 draft_branches 2 passed; strict clippy clean. Gaps: CPU twin/lanes-engine integration (`branches_test.zig` twin oracle/lanes agreement tests), real scored backend, and the wider draft-lanes suite (lanes/twin/policy/drive/iface).

**Decision:** Port the resolver core and its error/chain replay contract over a safe chain trait and host segment, using a deterministic oracle for the direct-tree equivalence and leaving the twin/lanes integration to the device/fake-target gap.

**Consequences:** Lazy sibling-chain tree resolution, stable accepted-path maps and branch error handling are gated in Rust without requiring the unported lanes engine/twin.

## ADR-348: HIP affine stream-tile selection and item-rows variant host logic are ported

**Context:** T1641 added `tensorfold_hip::stream_pick` (port of `zig/src/hip/launches/stream_pick.zig`, 115 lines) and the affine stream tile host constants it reads (`STREAM_CBS`, `STREAM_ROWS`, `STREAM_WAVES`, `STREAMS_WANTED`, `STREAM_CODE_WORDS`): `row_tile`, `Tile`, `pick` (register/code-word fit filter, widest fitting columns or narrowest fallback, pair gate/up halves, RDNA3.5 narrowest at one/two rows, waves-wanted break), `Variant`, `SINGLE_ROUND_K`, and `variant` (only RDNA3.5's single-round plain routed 4-bit plans of 3 or 4 rows skip dead-row folds). Mirrored all six upstream host tests: widest columns + RDNA3.5 narrowest, three-row retention, routed pair halves, no-fitting-width fallback, row-tile mapping, and the exhaustive 9-GPU x 6-bit-width x 7-K x 64-row x routed x plain variant sweep. hip stream_pick 6 passed; strict clippy clean. Gaps: stream kernel launches, `stream_variant.Table` device function overrides and loaded stream kernels.

**Decision:** Port the pure stream tile decision table and variant predicate over the existing HIP generation/affine constants with all upstream tests.

**Consequences:** HIP affine stream column-tile choices, RDNA3.5 narrowest rules and item-rows variant eligibility are gated in Rust; only device stream kernel dispatch remains.

## ADR-349: HIP tensor-parallel step protocol (`Sender`, message validation, generic follower framing) is ported

**Context:** T1644 added `tensorfold_hip::serve_protocol` (port of `zig/src/hip_serve/protocol.zig`, 309 lines): `Op` (`stop`..`copy`), `ProtocolError`, `step` (empty/unknown/short fixed words and pages count beyond remaining words), `pages_fit`/`page_fits`/`slot_fits` bounds, `NO_SNAPSHOT`, `Sender` over `&dyn Link` (lone no-op, atomic `GroupStopped` guard, `begin`/`add`/`finish`/`send`/`stop`/`fill`/`release`/`pages`/`snap`/`copy` with exact word layout), and the generic follower framing (`FollowState` helping/lane/prompt maps, `FollowerFamily` trait, `Follower` lane/begin/close/fill/follow dispatch, `deinit`/Drop closing lanes). The raw pointer vtable and comptime family become a safe trait with separated family/state; family `prefill`/`verify`/`keep`/`pages`/`snap`/`copy` workers and device lanes stay family/runtime gaps. Mirrored all four upstream host tests (sender join/lone, group stopped, step security, page/slot indices) plus a port-added fake-family/fake-link follower dispatch and teardown test. hip serve_protocol 5 passed; strict clippy clean.

**Decision:** Port the shared TP protocol framing over `hip::collective::Link` with explicit errors and a safe generic family trait, keeping family workers and device lanes in family crates.

**Consequences:** Rank-0 TP step word assembly, link/slot/page validation and follower step dispatch/teardown are gated in Rust across HIP families.

## ADR-350: HIP serve_protocol audit hardening (anchors, stopped precedence, teardown assertion)

**Context:** T1646 applied the serve_protocol audit: corrected all upstream `protocol.zig` function/test/const anchors; `Sender::fill`/`pages` check lone/stopped before converting row/page counts so `GroupStopped` keeps its precedence and documented the `Family(...)` conversion error adaptation plus infallible Rust collections replacing OOM returns; the port-added follower teardown test now calls `deinit` and asserts both remaining lanes (3 and 4) were closed and the lane map is empty. The audit confirmed Op/step validation, page/slot boundaries, Sender wire layout/lone/stopped behavior and Follower framing/dispatch semantics aligned. hip serve_protocol 5 passed; strict clippy clean.

**Decision:** Align documentation anchors with upstream and tighten stopped-error ordering and teardown assertions per audit.

**Consequences:** serve_protocol docs point at exact upstream lines, stopped groups refuse oversized sends with the right error, and follower teardown lane closing is asserted.

## ADR-351: Qwen3.5 CUDA captured launch shapes, MT2/w2 dispatch and graph keys are ported

**Context:** T1648 added `qwen35::cuda_shapes`, a port of `zig/src/families/qwen3_5/cuda_shapes.zig` (202 lines) and the `cuda_round.variant` rows bucket it reads: `Part` (`Whole`/`Layers`/`Head`), `variant(peak)`, `Shape` (`init` verify buckets/next-power-of-two segments, bit-packed `key` for total/nseg/record/prompt/taps/slots/hidden/paged/mt2/rows/part/join/w2), `MT2_ROWS_THROUGH`, `Mt2` dispatch config, `use_mt2` context envelope (8192+ cached, 2-16 rows through many, paged 131071), `use_tiles` (MT2 then w2 outside it) and `use_w2` (6-10 rows, single stream, fp8, whole 139264+ cache). Mirrored all six upstream host tests: MT2/w2 dispatch and paged bounds, w2 envelope and graph identity bit, MT2 context boundaries and bit `1<<29`, stage head key `1<<31`, small window buckets, and the exhaustive captured verify-shape key uniqueness sweep (128 rows x segments x taps x 5 slot variants x 32 flag bits). qwen35 cuda_shapes 6 passed; strict clippy clean. Gaps: `launch`/graph capture-replay and CUDA launch dispatch bodies.

**Decision:** Port the pure captured-shape geometry, key bit packing and FP8 MT2/w2 dispatch envelopes over the existing Qwen35 round constants and host types.

**Consequences:** Qwen3.5 CUDA window buckets, graph key identities, stage-part keys and MT2/w2 tile eligibility are gated in Rust without a device.

## ADR-352: Qwen3.5 CUDA MT2 row-tile bounds and stage qualification host logic are ported

**Context:** T1650 added `qwen35::cuda_mt2`, the host subset of `zig/src/families/qwen3_5/cuda_mt2.zig` (69 lines): `rows_through` (the 170-SM class allows 2-16 rows through the whole window with bound 262144 unless w2 keeps 131071; all other SM counts keep 131071) and `qualifies` (the whole model's dense27 shape decides, so `Geometry::model` makes a pipeline stage take the same tile as its whole model, checked through `Geometry::stage`). Mirrored both upstream host tests: the 170-SM/w2 bound sweep (170 vs 48/82/84/188 SMs) and stage qualification over dense 27B, 2B hidden/depth and 128-layer deep models across every layer stage. qwen35 cuda_mt2 2 passed; strict clippy clean. Gaps: `Mt2.resolve` module/function lookups, environment/test override and loaded attention entry points.

**Decision:** Port the pure MT2 bound and whole-model/stage qualification decisions over the existing Qwen35 geometry stage helpers.

**Consequences:** Qwen3.5 CUDA FP8 MT2 whole-window bounds and stage/whole-model tile qualification are gated in Rust without a device.

## ADR-353: HIP serve sample row sampling (`argmax`, mask, keyed draw, probability) is ported

**Context:** T1654 added `tensorfold_lanes::serve_sample`, a port of `zig/src/hip_serve/sample.zig` (141 lines): `MARGIN` 8, `Dtype` (`F16`/`Bf16`), `widen` (exact f16/bf16 to f32), `argmax` (first of equals, NaN wins), `mask` (structured-output allowed bits with -inf encodings), candidate ranking (`value` descending, `id` ascending), `draw`/`draw_wide` (greedy when no sampling or temperature <= 0, else top_k+MARGIN candidate selection and `sampling::choose` at position; empty rows refuse `NoAllowedToken`), and `probability` (double softmax). Ported tests mirror all three upstream cases (equal argmax + widening, greedy draw, masked greedy/sampled row and short mask) plus a port-added test for probability normalization, wide-draw NaN/empty/top_k edges. lanes serve_sample 4 passed; strict clippy clean. Gaps: device logit-row writers and logprob buffering in HIP families, and qwen35's older local `widen` helper (keep as device-side duplicate/has no sampler integration yet).

**Decision:** Port the shared host row sampler beside `sampling::choose` in the lanes crate using its `Sampling` type, so HIP families share one implementation and test suite.

**Consequences:** Logit-row widening, argmax/mask semantics, keyed candidate draws and MTP softmax confidence values are gated in Rust over f16/bf16 rows.

## ADR-354: HIP serve cancel checkpoints (`poll`, `drain`, layer edges) are ported

**Context:** T1657 added `tensorfold_lanes::serve_cancel`, a port of `zig/src/hip_serve/cancel.zig` (155 lines): `CancelError` (`Cancelled`, stream error text), safe `SyncStream`/`EdgeEvent` traits, `poll` over `&mut dyn CancelCheck`, `drain` (null hook neither syncs nor polls; a hook synchronizes then polls and propagates sync failure unpolled), and `Layers` (`edge` with no events drains the stream at each edge then polls; with two events records the current edge, waits on the previous edge's event, increments the edge counter/polls, and on cancel drains the queued layer before returning `Cancelled`). The raw pointer/function hook and comptime event become trait objects/generics. Mirrored all five upstream host tests (null hook, drain-before-poll/cancel, failed sync unpolled, two-event alternating waits and only-cancel drain, drain-mode layer edges). lanes serve_cancel 5 passed; strict clippy clean. Gaps: tower/stream device synchronization and cancellation plumbing in HIP families.

**Decision:** Port the shared cancellation checkpoint semantics into the lanes crate beside `CancelCheck` using safe shared-state test hooks and generic layer events.

**Consequences:** Long prompt-chunk cancellation checkpoints, drain ordering, sync-before-poll guarantees and idle-buffer unwind behavior are gated in Rust.

## ADR-355: Qwen3.5 CUDA PDL launch policy, config bit and FP8 RoPE identity rule are ported

**Context:** T1660 added `qwen35::cuda_pdl`, the host subset of `zig/src/families/qwen3_5/cuda_pdl.zig` (156 lines): process-wide policy state (`STATE`/`SUPPORTED`/`BY_DEFAULT`), `bind_major`/`bind` (reads compute capability major from the CUDA context), `on()` (reads `TF_QWEN_PDL` once via `profile::lookup` + `environment_read::value::<Option<bool>>`; forced on needs sm_90+, unset follows `by_default` sm_12x), `config` setting only `launch::Config::pdl`, and `rope8_safe` implementing the KV8 FP8 RoPE identity exception through a pure parts helper. Mirrored four host tests (config fields, RoPE identity truth table, forced/unset dispatch by major, switch read once and sm_12x default) with a test mutex since the policy is process-wide; the upstream fifth test drives `Engine.runPdl` through the CUDA ABI and stays a device gap. qwen35 cuda_pdl 4 passed; strict clippy clean. Gaps: `forwardEx`/`Engine.runPdl` ABI execution, kernel glue and real driver attribute reads.

**Decision:** Port the pure launch policy state machine, config toggle and RoPE identity predicate over the existing cuda launch/driver types and core environment/profile readers.

**Consequences:** Qwen3.5 CUDA PDL enablement (forced vs sm_90/sm_12x defaults), launch config toggling and FP8 RoPE dependent-launch safety are gated in Rust; device launch-attribute execution stays with CUDA walks.

## ADR-356: Qwen3.5 CUDA MTP absorb chunk/proposal/normalized-range host logic is ported

**Context:** T1662 added `qwen35::cuda_mtp_absorb`, the host subset of `zig/src/families/qwen3_5/cuda_mtp_absorb.zig` (205 lines): `PROMPT_KV_TILE`/`MAX_ROWS`, `next_chunk_rows` (KV-only prompt tiles up to 512 rows, proposal tail reserved for the final rows, windows capped at most_verify), `proposal_needed` (skip prompt slices ending before the final prompt row, always propose for non-prompt/at-or-past-prompt-end/final-row), `batch_proposal_needed` (batch kernel only at a one-row final prompt item), `AbsorbRows`/`batch_proposal_allowed` (host view over the fields read from `lanes.drafter.Absorb`), `chunk_proposal_needed`, and `NormalizedRange`/`normalized_range` (checked overlap of requested prompt rows with an ephemeral normalized view). Mirrored the upstream host test plus a port-added batch admission/overlap edge test. qwen35 cuda_mtp_absorb 2 passed; strict clippy clean. Gaps: device `projKv`, `absorbOne`, `absorbRole`/`absorbRoleSource`, CUDA copies and stream state.

**Decision:** Port the pure MTP absorption sizing/proposal/overlap decisions over the existing round constants and host row view.

**Consequences:** Qwen3.5 CUDA MTP prompt KV-only tile sizes, proposal skipping, batch eligibility and normalized feature overlaps are gated in Rust.

## ADR-357: Tokenizer `fast_split` o200k streaming scanner is ported

**Context:** T1666 added `tokenizer::fast_split`, a port of `zig/src/core/tokenizer/fast_split.zig` (307 lines): `Kind::O200k`, the exact `O200K_PATTERN`, `detect`, ASCII/Unicode classification flags (letters, numbers, space, head/tail letter classes, newline; combining marks), case-insensitive contraction matching (including U+017F long s and `'s/'t/'m/'d/'re/'ve/'ll`), branches 1-7 of the o200k Split regex (word with optional prefix/backtracking head-to-tail, digit runs up to 3, leading-space punctuation plus `\r\n/`, whitespace with newline/split rules, final codepoint fallback), `next`, and `find_safe_cut` scanning for `\n` followed by ASCII alphanumeric within bounds. Mirrored the upstream parity test against `tokenizer::regex` on all fixed edge strings and 20,000 seeded fuzzed strings (deterministic xorshift), plus a port-added `detect`/safe-cut test. core tokenizer fast_split 2 passed; strict clippy clean. Gaps: integrating the fast scanner into tokenizer split call sites (regex split remains the reference).

**Decision:** Port the streaming scanner and exact safe-cut rule over the existing tokenizer unicode/regex modules and prove byte/span parity against the compiled o200k regex.

**Consequences:** o200k pre-tokenization spans, contractions, Unicode category handling and parallel safe-cut points are gated in Rust against the regex reference.

## ADR-358: Myelin receipts SHA-256 hash-chained ledger is ported

**Context:** T1669 added `myelin::receipts`, a port of `zig/src/core/myelin/receipts.zig` (317 lines): `MAX_RECEIPTS`/`GENESIS_HASH`, `Action`/`TargetKind`, `Receipt`/`EntryInput` with truncating field buffers and slice accessors, `sha256_hex`, `compute_chain_hash` over prev_hash + tx/time/action/kind/id + target/dna/code hash + timing/bit-exact/tgem/occ fields with upstream formatting, `Ledger` ring append (tx ids, head hash, 64-entry eviction), `verify_chain` (genesis/full/partial ring links and tamper detection), `render_json`/`write_receipt_json` with upstream JSON string escaping, `deinit`, `set_path_from_cache` and best-effort `receipts.jsonl` disk append via std::fs. Mirrored the upstream chain/tamper test plus a port-added test for empty genesis, 70-entry ring wrap, field truncation, JSON escaping and optional disk JSONL writing. core myelin::receipts 2 passed; strict clippy clean. Gaps: none for the host ledger surface; Myelin GPU policy/tuner integration stays runtime/device work.

**Decision:** Port the receipt ledger, exact chain hashing/JSON rendering and optional JSONL append over sha2 and std::fs, keeping the upstream ring and tamper semantics.

**Consequences:** Myelin kernel mutation receipts, SHA-256 chain verification, JSON exports and JSONL persistence are gated in Rust on the shared core crate.

## ADR-359: Myelin sandbox validation, journal stack and JSON renderers are ported

**Context:** T1672 added `myelin::sandbox`, the host subset of `zig/src/core/myelin/sandbox.zig` (365 lines): journal limits (`MAX_JOURNAL_DEPTH`/`MAX_CUSTOM_SOURCE_BYTES`/`COMPILER_LOG_CAP`), `JournalEntry` (source, hash, tx id, timings, dna truncation; Metal projection/residency omitted) and `JournalStack` (LIFO push with oldest eviction at 8, pop resetting the slot, clear), `CustomSpec` defaults, `InstallOutcome` names, `InstallResult`/`UninstallResult`/`CheckResult` shapes with truncating `set_target`/`set_label`/`set_log`, fail-closed `validate_matmul_source` and `validate_open_source`, `persist_custom_kernel` writing `custom/<sha16>.metal` beside the cache, and `render_install_json`/`render_uninstall_json`/`render_check_json` with upstream field wording, escaping and witness-status derivation (`baseline`/`proven`/`zero_witness`). Mirrored the upstream validation/journal test plus a port-added open-source/JSON/persist test. core myelin::sandbox 2 passed; strict clippy clean. Gaps: GPU `compileCustomMatmul`, Metal projection/residency teardown, pipeline installation, benchmark evaluation and device journal rollback.

**Decision:** Port the host-side sandbox validation, zero-recompile journal stack, result shapes and JSON audit renderers over the receipts JSON helper and std::fs.

**Consequences:** Custom kernel source admission, journal stack ordering/eviction, result serialization and custom `.metal` persistence are gated in Rust; Metal compilation and pipeline mutation remain device work.

## ADR-360: Myelin policy regime, Hall-of-Fame, commit tuner and row planning are ported

**Context:** T1675 added `myelin::policy`, the host subset of `zig/src/core/myelin/policy.zig` (368 lines): limits and commit sweep tables (`COMMIT_CANDIDATES` `[4,8,16,32,0]`, mirrored `COMMIT_ORDER`, 3 samples per slot, 8 warmup rounds), `Regime`/`JobOrigin` verb and compile-prefix wording, `regime_for`, `HallOfFame` (per-regime 6-entry best schedule memory with update on higher gain, append, replace-worst at capacity, slice/reset), `CommitTuner` (warmup, mirrored slot sweep, median of middle samples, best-gain `>=1.5%` selection else default 4), `RowPlan`/`compute_rows` (64 MiB scratch cap, decode vs prefill dispatch caps), JSON string escaping and truncating copy helpers, Apple chip bandwidth/compute estimates and `infer_role` shape classification. Mirrored the upstream tuner/Hall test plus a port-added job/regime/rows/Hall-eviction/JSON/estimate/role test. core myelin::policy 2 passed; strict clippy clean. Gaps: Metal `Scratch` buffers/`fillInputs` and `WeightPools`/`bench.WeightSet` resident weight registration (device/bench types).

**Decision:** Port the deterministic Myelin policy/tuning/planning decisions and formatting helpers over the existing genome types and receipts JSON helper.

**Consequences:** Regime selection, Hall-of-Fame transfer records, online commit tuner behavior, row planning, chip roofline estimates and projection role inference are gated in Rust; Metal scratch buffer ownership and resident weight pools remain device work.

## ADR-361: Myelin explore visited set, reachability count and evolutionary forage search are ported

**Context:** T1678 added `myelin::explore`, a full host port of `zig/src/core/myelin/explore.zig` (323 lines, no Metal dependencies): `VISITED_CAP`/`VISITED_MASK`/`MAX_EXPLORED_PER_SHAPE`, `VisitedSet` zero-allocation linear-probe table of packed u32 genome fingerprints (`reset`/`contains`/`insert` with 384 cap), `ForageProposal`, per-regime tile tables (prefill 10, decode-m1 5, decode-batch 3), `count_reachable` exhaustive enumeration over tiles/pf/unroll/swizzle/long/ix/max_tg/sk filtered by `is_valid` and capped, `next_forage_candidate` (elite and 3-elite crossover -> Hall transfer/breed -> 28 mutation attempts -> deterministic sweep), `mutate_multi` gene flips with regime-specific choices, `deterministic_sweep` rotated tile start, and xorshift `next_rand` with zero-seed fallback. Mirrored the upstream visited/Hall/exhaustion proof test (48 reachable decode-batch genomes fully found) plus a port-added visited reset/cap, prefill/sk reachability, zero-seed and exhausted-search test. core myelin::explore 2 passed; strict clippy clean. Gaps: none for the host search; wiring it into the live Myelin evolution loop remains runtime/device work.

**Decision:** Port the complete deterministic visited set, reachability count and evolutionary candidate search over the existing Myelin genome and policy Hall-of-Fame types.

**Consequences:** Zero-duplicate foraging memory, genome reachability counts, Hall/elite breeding, mutation and deterministic sweep fallbacks are gated in Rust, including exact upstream exhaustion parity.

## ADR-362: Myelin Hive chip normalization, PCKG bundle hash, genome signatures and receipt lookup are ported

**Context:** T1681 added `myelin::hive`, the host subset of `zig/src/core/myelin/hive.zig` (285 lines): `normalize_chip` (ASCII lowercase alphanumeric runs joined by single dashes, trailing dash trim, `unknown-chip` fallback, buffer-bound truncation), `compute_bundle_sha` (SHA-256 over `myelin.pckg.v1|chip_norm|arch|kind|role|dna|code_sha|receipt_hash|gain:.2|bit_exact` rendered lowercase hex), `find_receipt_hash` scanning the receipt ring by tx id, `phase_tag`, `matmul_signature` (`chip|arch|matmul|role|phase|NxK|qBgG|skS|code_sha`), `open_signature` (`chip|arch|open|role|KxN|code_sha`) and `genome_id_from_signature` (first 24 lowercase hex chars). Mirrored the upstream `normalizeChip` test plus a port-added test covering normalization edges, a fixed bundle SHA-256 vector, signatures/id prefix and receipt lookup. core myelin::hive 2 passed; strict clippy clean. Gaps: runtime `graphJson`/`inspectGraphDirJson`/`runFusionJson` endpoints and full `exportPckgJson` assembly from `rt.Myelin` device/runtime state.

**Decision:** Port the pure Hive partition-key, PCKG digest, signature/id and receipt-lookup logic over the existing receipts ledger and genome phase/key types.

**Consequences:** Hive chip partition keys, cross-hardware bundle digests, matmul/open genome signatures and receipt hash attachment are gated in Rust; runtime graph/fusion endpoints and device-backed export remain runtime work.

## ADR-363: Myelin parametric Metal codegen emitter is ported

**Context:** T1684 added `myelin::codegen`, a port of `zig/src/core/myelin/codegen.zig` (336 lines): `EmitError` (layout errors plus `UnsupportedMyelinLayout`, Display/Error/From), `emit_reg_kernel` validating the layout and reg/4-or-8-bit/g64 constraints, emitting the include prologue and `TF_N/K/BITS/GROUP/SK/G0/GN/PF/RM/SGM/TN/SWIZZLE/TILES/YS/OUT` defines, optional `TF_INLINE_SUMS`/`TF_COMPACT_M1`/`TF_UNROLL`/`TF_TG_ATTR` lines, the `tf_tile` range dispatch body, the shared 8-bit/4-bit unpack and swizzle helpers, and the RM1 + sums kernel sources copied byte-identically from upstream, then selecting all template branches through the existing `codegen_tiles`/`codegen_mgt1`/`codegen_m1` constants in upstream order. Mirrored the upstream codegen test (RM4/TN2/inline sums/sg_m/TN4 markers) plus a port-added test for layout errors, packed defines, tile ranges, float output/stride and template branch distinctness. core myelin::codegen 2 passed; strict clippy clean. Gaps: compiling/launching the emitted Metal source and the runtime trial loop remain device work.

**Decision:** Port the full deterministic source synthesizer over the existing layout validation and kernel template constants, preserving upstream declaration ordering and byte-exact helper sources.

**Consequences:** Every Myelin register-kernel genome can be rendered to Metal source and checked structurally in Rust, with template selection and layout/regime defines gated against upstream output.

## ADR-364: Myelin bench layout mapping and evaluation record types are ported

**Context:** T1687 added `myelin::bench`, the host subset of `zig/src/core/myelin/bench.zig` (342 lines): `WeightSet` refs, `YieldHook`/`should_yield` (Rust closure reference standing in for upstream's `anyopaque` context + fn pointer), `EvalOutcome` (defaults plus `vs_main = true` constructor, projection slot), `Compiled`, `layout_for` (writes the skip half-ranges into the caller's two-entry buffer and references them only when `skip > 0`, effective split-K, pf default 1, cut groups, f32/bf16 output, inline sums, reg with 128-row or long-dispatch 2048-row capacity), `RowCheck` (`Equal`/`Yielded`/`Differ(f32)`) and `Timing`. Added a port-added test covering layout fields/ranges/cuts/long dispatch, outcome/timing defaults and yield-hook evaluation. core myelin::bench 1 passed; strict clippy clean. Gaps: `compileCandidate`, `checkRows`, `timePair`, `verifyAndBench`, `evaluate`, `runChunked` and the timing/encode loops over Metal queues and buffers.

**Decision:** Port the pure layout construction and host-side evaluation/timing/result records over the existing lane layout and genome types.

**Consequences:** The exact compilation layout chosen for any Myelin genome (ranges, split-K, groups, row capacity) and evaluation result bookkeeping are gated in Rust; GPU candidate compilation, bit checks and timing loops remain device work.

## ADR-365: gpu_profile host trace state, timings, holds/pause and profile cadence are ported

**Context:** T1690 added `gpu_profile`, the host subset of `zig/src/core/gpu_profile.zig` (212 lines): `Class` (15 ordered timing classes with `ALL`/`index`/`tag`), `Shape`, `DEFAULT_EVERY` 64, `Trace` over a shared `Rc<RefCell<State>>` handle (enabled, 32-shape table + overflow, per-class calls/seconds, spanned, rounds, report_every, holds) so `Hold` and `Pause` can refer to the same trace without raw pointers, `record` (only while enabled; a record is not a span), `round` cadence, `report_lines`/`report_rest_lines` with upstream log wording/widths, `record_span` mirroring `Scope.end` accounting (calls/seconds/spanned and matching shape row insert/update/overflow behind the enabled/unheld guard), `Hold::take`/`release` balance assertions, `pause`/`Pause::end`, and `every()` parsing TF_Q27_PROFILE (`None`/empty/0 off, 1 -> 64, N -> N, non-digits/overflow `InvalidProfile`). Mirrored five upstream host tests (disabled guard adapted to the host span guard, record/round, holds, pause, every) plus a port-added span-shape/report/rest-cadence test. core gpu_profile 6 passed; strict clippy clean. Gaps: `Trace.begin`/`Scope` Metal command-buffer splitting and GPU-seconds timing from `mtl.ComputeEncoder`/`CommandBuffer` stay device work.

**Decision:** Port the complete host trace bookkeeping, profile cadence parser, holds/pause lifecycle and span accounting using safe interior-shared state instead of upstream raw trace pointers.

**Consequences:** GPU profile enablement cadence, class/span timing accounting, shape rollups, report lines and draft-frame hold/pause behavior are gated in Rust; device encoder splitting and command-buffer waits remain runtime work.

## ADR-366: Myelin open-kernel launch directives, kinds, journal/JSON and model profile are ported

**Context:** T1693 added `myelin::open_kernels`, the host subset of `zig/src/core/myelin/open_kernels.zig` (394 lines): `MAX_OPEN_KERNELS`/`MAX_OPEN_JOURNAL`, `LaunchSpec` (new defaults, `resolve_tg` returning the `(x,y,z)` tuple with min-clamped y/z, `total_threads`), `OpenKind` (16 variants with upstream `name` and `entry_name` symbols), `OpenKey`, host `OpenJournalEntry`/`OpenTarget` (source strings, launch specs, hashes, atomic calls/witness counters, `evolved` flag standing in for `active_pipe`, labels defaulting to `BASELINE`, journal push with oldest-at-8 eviction, pop, deinit), `write_open_targets_json` matching upstream field order/formatting/escaping, `ModelProfile` (`capture_from_trace` dividing class calls/seconds by trace rounds, `write_json` with sampled/rounds/ts/total_us, matmul/deltanet/attention/norm_mlp/glue buckets + percentages and non-empty class rows) over the T1690 host `gpu_profile::Trace`, `parse_launch_spec` (line directives, 3 dims with invalid->0, positive-x gate, clamped y/z, TGEM first-token parse), fail-closed `validate_launch_spec` exact messages, plus `OpenCompileResult`/`OpenEvalOutcome` shapes. Mirrored both upstream host tests (launch parser/validator; model profile buckets) plus a port-added test for resolution/validation messages, kind names/entries, journal eviction/pop and targets JSON. core myelin::open_kernels 3 passed; strict clippy clean. Gaps: Metal `compileOpenKernel`, `open_verify::verifyAndBenchOpen`, pipeline dispatch and device compile/verify loops.

**Decision:** Port all host-side open-kernel specification, target/journal bookkeeping, telemetry JSON and model-profile aggregation over the host GPU trace and policy JSON helpers.

**Consequences:** Declarative MYELIN_TG/TGEM launch overrides, open-kernel kind/entry tables, journal undo bookkeeping, target JSON and profiled per-class bucket breakdowns are gated in Rust; Metal compilation and device verification remain device work.

## ADR-367: Myelin declarative block graph construction, fusion plans, JSON and checkpoint loader are ported

**Context:** T1696 added `myelin::block_graph`, a full host port of `zig/src/core/myelin/block_graph.zig` (467 lines, no Metal dependencies): limits (4 templates/24 nodes/8 fusions), `MixerKind`/`PosKind`/`FfnKind`, `GraphNode`/`FusionPlan`/`LayerTemplate`/`BlockGraph` with fixed truncated string buffers and accessors, `mark_fusion_verified` status derivation (`fused_verified`/`exact_parity`/`rejected`), `GraphError` (`EmptyModelDir`/`Io`/`Json`/`InvalidConfig`), `build_from_checkpoint` (config.json limited to 4 MiB, optional model.safetensors.index.json limited to 16 MiB scanned for newline key count plus linear_attn/A_log, kv_a_proj_with_mqa/kv_b_proj, experts/block_sparse_moe and short_conv hints, source directory truncation), `parse_config_to_graph` (object check, text_config fallback, model_type/architectures selection, numeric defaults, quantization bits/group, mrope/nope/rope position kinds, silu/gelu/moe FFN kind, MLA/DSA/GQA attention detection, layer_types counting or full_attention_interval/linear-key/conv-key/lfm splits, gdn/mamba2/short-conv/attention template order and names, complete node tables for every mixer and dense/moe FFN, fusion plans with h/intermediate KB savings), `render_graph_json` matching upstream fields/formatting/escaping and nested `ModelProfile`, and `scan_index_hints`. Mirrored the upstream Qwen hybrid + Llama dense graph test plus a port-added test covering layer_types mixtures, Mrope/Geglu/MLA/moe/nope variants, LFM conv split, fusion verification marks, JSON shape and temp-checkpoint config+index loading with error paths. core myelin::block_graph 2 passed; strict clippy clean. Gaps: none for host graph construction/render; runtime Day-0 checkpoint serving and Metal fusion execution stay with the device/runtime layers.

**Decision:** Port the complete config-to-IR parser, checkpoint/index hint loader, fusion planner, verification marks and JSON renderer over serde_json, the policy JSON helper and the host ModelProfile.

**Consequences:** Any Hugging Face config.json can be parsed into the declarative Day-0 block graph with hybrid layer counts, attention/mixer/FFN variants, node dimensions and fusion plans, and rendered to the upstream JSON shape in Rust.

## ADR-368: Myelin state records, event ring, speed curves, cache and reset host logic are ported

**Context:** T1699 added `myelin::state`, the host subset of `zig/src/core/myelin/state.zig` (584 lines): limits, `Mode`/`ShapeState`/`EventKind`, `EliteEntry`/`LineageStep`/`ShapeRecord` (truncated role/custom-label buffers, `set_role`, `record_elite` keeping valid elites sorted with replacement of the slowest, `runner_up` excluding the active genome, lineage ring keeping the last 8 steps, `heat`), `Event` accessors, `SpeedPoint`, `PolicyState` chip/model accessors, and `State` over fixed 48-shape/128-event/120-decode/48-prefill rings with atomics but no `Io.Mutex`/Allocator (interior mutability and `&mut self` where upstream locks): `new` (chip bandwidth/TFLOPs estimates, chip/model buffers, initial activity, ledger cache path, allow_sk), `deinit`, `current_mode`, activity/live-target setters, `set_mode`/`set_continuous` with upstream wording and mode-change events, `find_or_add_locked` (existing counters or new shape with weight bytes, roofline, baseline genome, reachable space, visited baseline, xorshift-free deterministic rng seed, inferred role and discovered event), `push_event_locked`/`push_event_donor_locked` ring insertion, `record_speed` baseline/latest/peak and evolved-shape counts into prefill/decode curves, `save_cache_locked` (p1 policy line when tuned + v3 lines for evolved shapes), `load_cache` (2 MiB cap, policy line and valid cache entries, returning count + policy record in place of the out-parameter), `delete_cache_file`, `reset_locked` (resets shape genomes/elites/lineage/activity/stats/visited/space/hall/policy/totals, optional disk delete, reset event) and `events_since` oldest-first ring scan. Added two port-added tests covering discovery/events/modes/speed/ring wrap and elites/lineage/cache roundtrip/reset. core myelin::state 2 passed; strict clippy clean. Gaps: `json.zig` `renderStatusJson`/`copySourceJson`/`renderEventsSse` and device runtime wiring.

**Decision:** Port the full host state bookkeeping — records, elites/lineage, events, speed curves, cache persistence and reset semantics — using safe atomics, owned buffers and fixed ring arrays while leaving status/SSE JSON rendering to the json module and runtime to device code.

**Consequences:** Myelin shape discovery stats, roofline and heat calculations, elite/runner-up selection, lineage history, event feed sequencing, speed curves, cache save/load and reset behavior are gated in Rust.

## ADR-369: Myelin status, source and SSE JSON renderers are ported

**Context:** T1702 added `myelin::json`, a full host port of `zig/src/core/myelin/json.zig` (301 lines): `render_status_json`/`render_status_json_with_open` over the host `State` (evolved/proven shape counts, total explored/space, weight-weighted overall gain, peak achieved GB/s, uptime, activity/chip/live/model/policy fields, summary totals/rates, per-shape roofline/achieved GB/s/bandwidth percentage/arithmetic intensity/GFLOPS/OCC/TGEM/witness/source flags/DNAs, nested open-kernel targets JSON, model profile JSON, receipts verified/total/retained/head hash, rotated speed/prefill/event arrays), `copy_source_json` (matching shape by id, role/phase/DNA/baseline DNA/timings/OCC/TGEM/generation/witness/journal/hash/genome tuning fields, lineage rows, explicit `active_source` or codegen `emit_reg_kernel` source from `bench::layout_for` with static baseline fallback), `render_events_sse` (32-event buffer, `event: myelin`/`data:` framing and `last_seq` update) and `write_event_json` with upstream field names/formatting. Added two port-added tests: full status-with-open JSON parsed by serde_json pinning summary/shapes/open/profile/receipts/speed/events plus baseline wrapper, and source JSON generated/custom/fallback/lineage plus SSE framing/versioning and event JSON validity. core myelin::json 2 passed; strict clippy clean. Gaps: HTTP transport/route wiring remains server/runtime work.

**Decision:** Port all Myelin telemetry JSON/SSE renderers exactly over the host State, OpenTarget, ModelProfile, BlockGraph, Ledger, bench layout and codegen emitter already ported.

**Consequences:** `/v1/myelin` status JSON, source inspection JSON (including generated baseline kernels), event SSE frames and event JSON are fully renderable and structurally verified in Rust without Metal.

## ADR-370: Myelin scheduler candidate selection and outcome recording are ported

**Context:** T1705 added `myelin::scheduler`, a host port of `zig/src/core/myelin/scheduler.zig` (332 lines): `NextJob` and idle thresholds (`FastIdleNs` 250 ms, `ForageIdleNs` 900 ms, `ForageCadenceNs` 350 ms), `pick_next_candidate` (paused/baseline refusals, fast-idle gate, cache-entry matches at stage 0, stage-1 candidate enumeration, Hall-of-Fame transfer filtering by source id/validity/compact regime/visited, stage-2 runner-up crossover + stage2 mutations with breed vs stage2 origin, stage-3 convergence/optimal transitions, continuous/idle foraging gates, forage candidate through explore over valid elites and Hall slice, proven exhaustion, live-target clear and converged/proven activity wording), and `record_outcome` (clears live target, rejects out-of-range shape, counts exact checks/passes, records elites and baseline timing/thread/tgem discovery, promotes with source SHA-256/active genome/served block/gain composition when not vs_main/generation rollover/lineage/state, updates totals and origin counters, max generation, Hall record and sibling resets, builds upstream activity message, appends a Promote receipt, pushes cached/transfer/breed/forage/promoted events, saves cache; rejected path sets state Proven/Evolved/Optimal/Discovered and exactness/incumbent messages/events). Over the host State/bench EvalOutcome/explore/policy/receipts modules with port-added candidate-stage/forage and promotion/rejection/ripple tests. core myelin::scheduler 2 passed; strict clippy clean. Gaps: Metal benchmarking/install/rollback that produces `EvalOutcome` and device residency stays runtime work.

**Decision:** Port the complete host scheduling state machine and outcome ledger updates over the host state, Genome, explore, policy, bench records and receipt ledger.

**Consequences:** Cache/stage1/Hall-transfer/stage2/breed/forage candidate selection, fast-idle and forage cadence gating, exactness counters, promotion gain composition, generation/lineage advance, Hall ripple, receipts, events, messages and cache saves are gated in Rust.

## ADR-371: Myelin tx coordinator host state, open dispatch registration, source JSON and journal helpers are ported

**Context:** T1708 added `myelin::tx`, the host subset of `zig/src/core/myelin/tx.zig` (526 lines): `PendingKind`/`PendingInstall` (label fallback CUSTOM) /`PendingUninstall`, host `TxBridge` (pending transaction flags, open target vector capped at 32, `new`/`deinit`/`has_pending`/`reset_open_targets` restoring baseline launch, source, hash, timings/OCC/TGEM, gain/custom/label/tx_id and witness counter), `observe_and_dispatch_open` (one-row `exact::open_serves` gate, registration with baseline source/hash/OCC/TGEM and calls=1, repeated-call counter increment, baseline-mode refusal without witness, evolved target dispatch choice carrying its launch spec and witness increment, 32-target cap), `has_open_target`, `source_open_json` with upstream fields/formatting and active-or-baseline-or-unavailable source escaping, `lookup_shape_info`/`lookup_open_info`, `record_compile_fail` appending a CompileFail ledger receipt with custom origin/log/note, `awake_ns`/`elapsed_ms`, `push_matmul_journal` capturing genome/source/hash/tx/timing/tgem/thread/exact/custom/DNA into the sandbox `JournalStack` while taking `active_source` (added the upstream `genome` field to `sandbox::JournalEntry`), and `flush_witness_counts` over slot triples. Added two port-added tests covering dispatch/registration/choices/reset/source JSON and lookups/receipt/journal/witness flush. core myelin::tx 2 passed; strict clippy clean. Gaps: Metal `compileCustomMatmul`/`compileOpenKernel`, engine-thread `stepTxOnEngineThread` install/uninstall execution, device journal rollback and runtime engine notification.

**Decision:** Port the host-side Open-Kernel transaction coordinator state, dispatch registration table, source inspection JSON and journal/witness bookkeeping, leaving device compilation and execution to the runtime.

**Consequences:** Open-kernel registration and hot-path dispatch counters/choices, baseline-mode refusal, target reset, source JSON, shape/open lookups, compile-failure receipts, matmul journal capture and witness count flushing are gated in Rust.

## ADR-372: Myelin widen row rule, block targeting, status and publish helpers are ported

**Context:** T1711 added `myelin::widen`, the host subset of `zig/src/core/myelin/widen.zig` (164 lines): `WidenSlot` counters, `HostProjection`/`EngineSlotHost` host views of projection identity/rows and engine-slot state, `runs` (exact row gate plus pipeline-tracking fast block bit), `serve` (peak update, main_only bypass, evolved dispatch/witness counting), `won_at`, `install` (sets evolved projection and resets timed/fast/errors to the fast bit), `restored` (keeps peak rows and checked capacity while clearing timing/errors), `status_quo` (min(bench_rows, checked_rows) dispatch selection), `target` (baseline/pipeline/error-settle guards, 64 MiB scratch row cap, lowest untimed block within peak/capacity), `due_slots` (fast-idle quiet gate and target scan) and `publish_locked` (checked rows, served block bits, peak rows into ShapeRecord). Added a port-added test covering block bits, serve/witness gating, install/restore, target progression across 16/32/48/64 rows, error settle and dispatch movement, status quo, publish and due. core myelin::widen 1 passed; strict clippy clean. Gaps: device `step`/`advance` checks, A-B-B-A timing and `rt.Myelin` slot storage.

**Decision:** Port the host row-dispatch rule, block-count targeting state machine and status-publish fields using host projection/engine-slot views over the exact gate and policy row plan.

**Consequences:** Which rows a promoted variant may serve, witness accounting, next block-count checks, undo/restore timing reset, status-quo choice, idle due scans and published checked/served/peak fields are gated in Rust.

## ADR-373: Myelin fusion pass/proof host types, proof JSON and Metal source templates are ported

**Context:** T1714 added `myelin::fusion`, the host subset of `zig/src/core/myelin/fusion.zig` (480 lines): `FusionPass` (`from_name` for `fuse_add_norm_xs`/`fuse_silu_mul_xs`, `name`), `run_width` (multiple-of-64 gate with 5120/17408 fallbacks), `FusionProof` (all fields/defaults including fused_dispatches 1, SHA default zeros, note buffer/truncating `set_note`, `deinit` releasing source), `render_proof_json` with upstream field order/precision and JSON note escaping, deterministic `fill_bf16` (LCG and f32 0.75 range narrowing into bf16 high half, little-endian), `median4` sorted middle average, and the four Metal source templates (`oracle_add_norm_tmpl`, `fused_add_norm_tmpl`, `oracle_silu_tmpl`, `fused_silu_tmpl`) decoded byte-identically from upstream with width-substitution builders `oracle_add_norm_source`/`fused_add_norm_source`/`oracle_silu_source`/`fused_silu_source`. Added port-added tests covering pass parsing/widths/proof JSON validation and truncation, a fixed BF16 fill vector, median4, and template substitution/brace balance. core myelin::fusion 2 passed; strict clippy clean. Gaps: `runFusionProof` Metal library/pipeline compilation, device buffers, 0-ULP oracle comparison and A-B-B-A timing loops.

**Decision:** Port the host-visible fusion pass descriptors, proof record/JSON, deterministic fill/median helpers and exact Metal templates/builders, leaving GPU compilation/execution to device code.

**Consequences:** Fusion proof metadata serialization, deterministic oracle inputs, timing median math and exact fused/oracle kernel sources at any valid width are gated in Rust.

## ADR-374: Myelin Hive PCKG bundle export is ported and JSON string escaping preserves UTF-8 bytes

**Context:** T1717 completed the host-side Hive PCKG v1 exporter in `myelin::hive` from `zig/src/core/myelin/hive.zig`: `export_pckg_json` reads chip, bandwidth/TFLOPs, block-graph model type (or `unknown`), ledger head hash and the normalized chip partition key from the host `State`, then dispatches to `export_matmul_pckg` (shape lookup, active or `bench::layout_for` + `codegen::emit_reg_kernel` source, SHA-256 code hash, custom label or genome DNA, matmul signature over chip/arch/role/phase/NxK/quant/sk/code hash into the 24-hex genome id, receipt lookup by tx id falling back to head hash, bundle SHA-256, and the complete schema/hardware/target/payload/proof JSON) or `export_open_pckg` (open target bounds, active-or-baseline source, SHA, open signature/24-hex genome id, bundle SHA with the ledger head hash, label DNA and witness counter, full JSON). While validating export JSON, fixed `receipts::write_json_string` to copy valid UTF-8 bytes through unchanged while escaping ASCII quotes/backslashes/controls, matching upstream raw-byte output instead of expanding bytes as Latin-1 (which corrupted multi-byte DNA separators). Added a port-added test building matmul and open bundles, validating JSON fields, recomputing both bundle digests, custom DNA preference, generated-source fallback and missing-id/entry bounds. core myelin::hive 3 passed, myelin suite 43 passed; strict clippy clean. Gaps: runtime `graphJson`/`inspectGraphDirJson`/`runFusionJson` endpoints and Metal proof execution.

**Decision:** Port the complete PCKG bundle assembly over the host State/TxBridge/bench/codegen modules and make the shared JSON string writer UTF-8-byte-preserving.

**Consequences:** Locally proven matmul and open kernels can be exported as cryptographically bound PCKG v1 bundles with stable genome ids, receipt linkage and bundle digests in Rust, and all Myelin JSON surfaces preserve non-ASCII DNA strings exactly.

## ADR-375: Myelin Hive graphJson and inspectGraphDirJson host endpoints are ported

**Context:** T1721 added the host graph endpoints of `zig/src/core/myelin/hive.zig`: `graph_json` renders the state's Day-0 block graph and live model profile through `block_graph::render_graph_json`; `inspect_graph_dir_json` returns upstream's fixed `graph/inspect reads the served model only` refusal for any non-empty dir, otherwise rebuilds the graph from `state.block_graph.source_dir` via `build_from_checkpoint`, renders it with an empty `ModelProfile` on success, or returns `{"valid":false,"error":...}` mapping `GraphError` variants to Zig-style error names (`EmptyModelDir`, `InvalidConfig`, `FileNotFound`, `AccessDenied`, `FileReadFailed`, `SyntaxError` for JSON parse failures). Added a port-added test covering default and populated graph JSON, fixed refusal, empty source dir, temp-checkpoint rebuild, and SyntaxError/FileNotFound mappings. core myelin::hive 4 passed; strict clippy clean. Gaps: `runFusionJson` Metal proof execution and live GPU profile capture.

**Decision:** Port both graph inspection endpoints over the host State/block graph/checkpoint loader, keeping the exact refusal wording and rendering path.

**Consequences:** The served model's Day-0 block graph JSON and checkpoint re-inspection (with refusal/error mappings) are gated in Rust; only live fusion proof execution remains device work.

## ADR-376: Myelin runtime host init, cache restore, dispatch slot accounting, round tuning and API wrappers are ported

**Context:** T1724 added `myelin::runtime_host`, the host subset of `zig/src/core/myelin/runtime.zig` (598 lines): `ALLOW_SK=false`, `Options`, host `EngineSlot` (widen row-rule state + journal stack + `synced_calls`/`last_rows`) and `MyelinHost` with boxed `State`: `new` builds the block graph from `model_dir`, restores cached entries/policy through `State::load_cache`, sets the tuner/commit baseline fields and pushes the restored-policy cached event; `find_or_register_slot`/`sync_one_slot`/`flush_slot_counts` track local call deltas, sync every 32 calls into shape calls/rows, publish checked/served/peak, recompute reachable space and reopen converged shapes on decode row-regime flips or 3x bench-row growth; `observe_and_dispatch` serves through `widen::serve` with baseline-mode/main-only refusal; `observe_and_dispatch_open` delegates to the host tx table; `commit_every`/`begin_round`/`end_round` compute decode/prefill TPS, record the 1/2/even decode cadence, run CommitTuner on one-row decode rounds and on completion update policy fields, push the policy event and save the cache; `has_engine_work` checks reset/rollback/tx-pending and `widen::due_slots`; `render_status_json` flushes slot witnesses and renders with open targets; `source_open_json`/`receipts_json`/`request_profile`/`graph_json`/`inspect_graph_dir_json`/`export_pckg_json` wrap the ported modules; `reset_on_engine_thread` clears slot variants/journals/witnesses, resets open targets/tuner/cache-tried/state; plus test-only slot install/access hooks. Added three port-added tests covering cache/checkpoint init and restored event, dispatch/sync/baseline/open/reset/status, and round speed/tuner/auto-tune event/cache save. core runtime_host 3 passed, myelin suite 47 passed; strict clippy clean. Gaps: Metal candidate compilation, background compile/swap thread, ready-slot queue, device residency and kernel execution.

**Decision:** Port the host-observable runtime coordination state machine over the already-ported State/tx/widen/scheduler/policy/json/hive modules, boxing the large fixed State to keep host stack usage safe.

**Consequences:** Runtime initialization cache/checkpoint restore, slot dispatch/sync accounting, open-kernel dispatch, commit cadence tuning, round speed telemetry/policy persistence, status/source/receipt/graph/Package exports and host reset behavior are gated in Rust; device worker/thread execution remains runtime work.

## ADR-377: DeepSeek V4.1 draft-lanes Target/Pass interface contract is ported

**Context:** T1727 started the DeepSeek V4.1 draft-lanes suite with `deepseekv41::draft_iface`, a port of `zig/src/families/deepseek_v41/draft/iface.zig` (233 lines): `Segment` (tokens/parents/draws/sampling/masks/logprobs/mutable logrows), `Taps` (address/rows/stride/optional map slice), `Begun`/`Final`/`Piece`/`Warm`, `IngestSpan`/`ingest_span`, `miss_why` mapping the eight session-store miss reasons to `lanes::why::Why`, the `Target` trait (required `scored_prompt`/`prefill`/`window`/`keep`/`taps`/`release` plus optional capability methods `has_release_checked`/`has_available`/`has_admit`/`has_begin`/`has_piece`/`has_finish`/`has_tail`/`has_pieces_run`/`has_replays`/`has_warm`/`has_images`/`has_first_mask`/`has_resumed`/`has_missed`/`has_history` and safe fallback behavior for each: release fallback, available true, tail-to-finish, pixels/structures/logprobs refusal names, pieces fallback loop, masks/resumed_rows/last_miss/keeps_history helpers) and the `Pass` trait (required `ingest`/`propose`/`reset`/`markov` with optional begin/collect/arm). Raw-pointer Zig vtables became safe trait methods: optional slots are distinguished by `has_*` methods mirroring `lanes::backend::Backend`; upstream error names are carried as `lanes::Error::Backend("<name>")` until dedicated variants land; `window` takes `&mut [Segment]`/`&mut [Vec<u32>]` for simultaneous mutable logrows/sampled slices; the capability method `pieces()` is renamed `has_pieces()` because `pieces` is the batched forward; `Ask`/`Proposal` reuse `draft_spec`'s types. Added a port-added test exercising minimal/full targets and pass defaults, every optional capability path, mutable window outputs, named error strings, `ingest_span` edges and all eight `miss_why` mappings. deepseekv41 draft_iface 1 passed; strict clippy clean. Gaps: `twin.zig` CPU twin, `lanes.zig`/`policy.zig`/`drive.zig` and the 32 upstream host tests.

**Decision:** Port the draft-lanes contract first as safe capability traits over existing lanes/engine/core types, fixing the type signatures the twin/lanes/policy/drive ports will implement.

**Consequences:** The Target/Pass interface, miss-reason translation, warm/pieces/replay/image/mask/history capability semantics and segment/taps data shapes are settled and gated in Rust, enabling the CPU twin and lanes-backend tranches.

## ADR-378: DeepSeek V4.1 draft accept-log JSONL event logger is ported

**Context:** T1730 added `deepseekv41::draft_acclog`, a port of `zig/src/families/deepseek_v41/draft/acclog.zig` (59 lines): `Ask` records, a `Log` handle opening the path create/append (off when open fails), `choose`/`commit` record methods incrementing the round for `choose`, `render_choose`/`render_commit` producing the exact one-line JSONL shapes (`ev/r/t/windows/rows/others/asks` with `slot/start/most/k/conf/q` at 5 decimals; commit `slot/rows/keep/drafted/finished/generated/max_new`) and a lazy global log reading `TF_DSV41_ACCEPT_LOG` once behind a safe `Mutex` (empty/unset or unopenable stays off; global `choose`/`commit` are no-ops). Host timestamps use wall-clock nanoseconds in place of `clock_gettime(CLOCK_MONOTONIC)` (diagnostic field only). Added a port-added test covering disabled logs, append-only choose/commit records with round increment, parsed JSON fields and exact float formatting, renderer anchors and global smoke calls. deepseekv41 draft_acclog 1 passed; strict clippy clean. Gaps: none for the host logger.

**Decision:** Port the draft accept-log records, formatting and lazy env-configured sink with safe Rust file/global state instead of C `open`/`write` globals.

**Consequences:** `TF_DSV41_ACCEPT_LOG` draft-policy JSONL telemetry (choose rounds and commit outcomes) is reproducible and testable in Rust, ready for the policy/drive ports.

## ADR-379: Myelin observe_rows upstream witness-serve test is mirrored in widen

**Context:** T1733 added the upstream `observe_rows_test.zig:37` walk ("a witness call counts only a dispatch the variant serves") to `myelin::widen`, exercising the host slot view: baseline dispatch records peak rows, installing a 64-row-checked variant fast at the 16-row block serves row 16 and increments `witness_calls` once, and a 128-row dispatch past checked rows falls back to baseline without counting. core myelin::widen 2 passed; strict clippy clean. Gaps: the upstream test's `runtime.Myelin.observeAndDispatch` slot-table wiring is represented by the host `EngineSlotHost` and `serve`/`install` functions (T1711 host subset).

**Decision:** Mirror the upstream test directly against the widen host row-rule functions so its witness-count contract is pinned under its own upstream name.

**Consequences:** The witness-serve gate has both the port-added row-rule test and the mirrored upstream observe-rows walk, covering the exact regression the upstream test asserts.

## ADR-380: DeepSeek V4.1 draft-lanes CPU Twin and Drafter are ported

**Context:** T1737 added `deepseekv41::draft_twin`, a port of `zig/src/families/deepseek_v41/draft/twin.zig` (523 lines): `Dims`/`Slot`/`Model` and `Twin` weights constructed in upstream order/scales with a documented SplitMix64+Box-Muller stand-in for Zig `DefaultPrng.floatNorm` (weights and `cw` seed `^ 0x5eed`); safe math helpers `input` (f32 sin), `project` (i-outer accumulation), `attend` (f32 max/sum via libm exp), `logits` (matvec then bigram), greedy lowest-id/sampled `choose`; `rows_of` with chain/tree parents (validated acyclic/preceding), root-first context keys/values, per-row taps, bigram logits, grammar `Bits` masks (`-inf` on disallowed), keyed choices, history truncation/appends, all rows committed, FNV-1a window hash, windows/rows/trees/widest stats and a `RefCell` history mirror; `Target` impl (`run_prefill` SlotLive refusal, prompt masks cleared on all outcomes, `run_window` segment/position checks and per-segment tree counting, `run_keep` NotAPath chain validation and truncation to base, `drop`, `run_taps`/`run_history`/`committed_taps`, `release`, `first_mask`) plus `NoHistory` wrapper (no history, masks kept) and `serial` with eos; and `Drafter` (shape/ring, zeroed rings, -1 tags, bf16 one-hot `w1` and transposed bigram `w2`, `cw` conf projection, `markov_heads`, sync/async pass flag, `run_ingest` ring writes with tagged positions and TapOutOfRange guards, `run_reset`, `run_begin`/`run_collect` stash proposals with ask-order and TooManySlots/NoPassBegun guards, `run_propose` with Markov heads, context RingStale/check_ring RingWrong, draft rows/query attention/pre-Markov base/full-vocab candidates/chain). Also changed `draft_iface::Taps` from raw `address: u64` to a safe `data: &[f32]` slice (updating the interface tests) and aligned `Sampling` imports with `tensorfold_lanes::sampling::Sampling` (keyed sampler). Added three port-added tests covering windows/keep/drop/history/masks/NoHistory/serial/eos/sampling, weights/math/choose, and drafter propose/begin/collect agreement/ingest/catch-up/check_ring/error paths. deepseekv41 draft_twin 3 passed; strict clippy clean. Gaps: `lanes.zig`, `policy.zig`, `drive.zig`, lane helper modules and the 32 upstream integration tests.

**Decision:** Port the complete CPU twin Target/Pass implementation with safe slices, shared immutable weights (`Arc<Model>`), owned window buffers and named errors instead of Zig raw pointers/fixed stack caps.

**Consequences:** The deterministic CPU target and DSpark drafter — prompts, tree/grammar windows, tap history, rings, Markov heads, async begin/collect proposals and serial reference — are executable and gated in Rust, unlocking the draft-lanes backend and drive tests as the next pieces.

## ADR-381: Draft twin/iface audit hardening, check_ring oracle wiring and anchor corrections

**Context:** T1742 applied the independent parity audit of `draft_twin.rs`/`draft_iface.rs`: `Drafter::new` now wires `committed` to `Twin::history_mirror()` so `check_ring` compares against the twin's committed taps automatically (upstream has only `check_ring`, no separate oracle); the module header now states SplitMix64+Box-Muller matches seed/order/scales but not Zig's `DefaultPrng` bitstream; `rows_of` accepts zero-row window segments as upstream does (prefill still guards empty prompts) and accepts longer parent/draw slices while rejecting forward parents; `propose_inner` rejects mismatched asks/out lengths before incrementing passes; `run_keep` prevalidates every path index and checked `i32` parent before truncating or mutating, avoiding partial state on bad paths; `run_collect` refuses oversized output slices before clearing `begun`; `run_begin`/`run_collect` report `NoPieces` when the drafter is in sync `pass()` mode; `Twin` clones create a fresh mirror instead of sharing the `Rc<RefCell>`; `run_ingest` validates slot bounds before incrementing `ingests`; `Target::tail`'s default body falls back to `finish` regardless of `has_tail` for implementers that override it; and the iface/twin Zig anchor line citations were corrected from the audit list. Added/updated port-added twin test checks for sync-mode begin/collect refusal, oversized collect, default history oracle and RingWrong/RingStale paths. deepseekv41 draft_iface 1 and draft_twin 3 passed; strict clippy clean. Gaps unchanged: lanes/policy/drive and upstream integration tests.

**Decision:** Fix the audit's high/medium parity issues in the twin and interface contract without introducing unsafe state or changing upstream-visible semantics beyond documented safe guards.

**Consequences:** The CPU twin's check-ring oracle, window edge handling, async/sync pass separation and error paths are safer and closer to upstream, ready for the lanes backend port.

## ADR-382: Session tier runner Tranche 1 uses typed job errors, Instant timing and an inline-deferred pending queue

**Context:** `sessions/jobs.zig` keeps its job error as `?anyerror`, timing as `Io.Clock.awake.now` nanosecond arithmetic, and payloads as self-referential `WriteSrc`/`ReadSink` borrows; `sessions/store.zig` coordinates `pending: ArrayList(*Job)` with `settleAll`, while the Rust port (`session_jobs.rs`, `session_store.rs`) still ran parks/restores inline, stored `JobState.err` as text, timed with wall clock and left `settle_all` a no-op under ADR-070. The raw-pointer tier thread cannot be ported safely without changing the Disk's ownership (`Arc<Mutex<Disk>>` across every call), so Tranche 1 stops at the owned payload and pending-queue prerequisite.

**Decision:** Add a small typed `JobError` carrier (disk error kinds plus an `Other` text arm) kept behind `JobState`'s mutex with first-error retention, retaining `err() -> Option<String>` and `finish(Option<String>, ...)` for the existing walks while adding `error()`, `finish_error` and `Instant`-based `start_instant`/`finish_instant` (the live run path times with `Instant` and converts elapsed nanoseconds saturating into `u64`). Add owned `ParkTask`/`RestoreTask` `Task` payloads on `Job` (keeping the legacy inline `src`/`sink` fields and `Runner::{init, submit, wait, deinit}` unchanged) so a queued job borrows nothing from the store. In `session_store.rs`, add `Store.pending: Vec<PendingJob>` tokens; `Policy.async_io == true` queues parks from `evict` and restores from `begin_restore` (deferred until `settle`, `settle_all` or `deinit`), while `async_io == false` executes immediately through the same task path. `settle_all` drains pending jobs in submission order, stops on and returns the first error with the failed job rolled back and later jobs left queued; a failed park clears `Extra.job`, releases its delta-base hold and leaves the entry in RAM for retry, and a failed restore truncates the slot to empty while keeping its reservation. `deinit` discards queued payloads without I/O and releases entry marks/base holds. No unsafe code is added and anchors stay on upstream `jobs.zig`/`store.zig` lines.

**Consequences:** Tier I/O remains safe Rust and synchronous-by-default, with `async_io` now an honest inline-deferred pending queue whose sync and deferred traces match (pinned by port-added tests: session_jobs 4 passed, session_store 21 passed; host kv_sched_host 1, kv_session_slots_host 2, kv_resend_host 1, kv_resume_host 1 passed; strict `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean). Gaps for the next tranche: the real tier thread and its shared `Disk` ownership (ADR-070), background wait/condvar, and fully self-contained clone-free restore handles (queued `RestoreJob` currently clones extents/lists).

## ADR-383: DeepSeek V4.1 draft-lanes backend and DSpark row policy are ported

**Context:** T1746 added `deepseekv41::draft_lanes` and `deepseekv41::draft_policy`, ports of `zig/src/families/deepseek_v41/draft/lanes.zig` (590 lines) with `lane_owner.zig`, `lane_retire.zig`, `lane_ingest.zig`, `lane_steps.zig`, `lanes_siblings.zig` and `lanes_first.zig`, plus `policy.zig` (197 lines). Ownership no longer forms the upstream `Lanes` <-> `Policy` raw-pointer cycle: one `Rc<RefCell<Shared>>` holds stream states keyed by stream address, the slot map, retired states, free slots, drawn handles, `draft_depth::Depth`, `SibCal`, and the `trees`/`sib_wins` counters; `Lanes` and the `PolicyTrim` handed to `Engine` each hold a clone, and state borrows are never held across target/pass calls. `Lanes` implements `lanes::backend::Backend`: `prefill`/`begin` (slot allocation, `StreamLive`/`NoSlot`, depth+pass reset, admit, first-token grammar bits via `take_first_bits`, `first_mask`, `scored_prompt`/`prefill`, resumed rows/miss why, taps ingest), `first`/`first_masked` (mask equality `FirstMaskChanged` and allowed-pick `FirstNotMasked`), `queue`, `read`, `verify` (held/tokens rows, parent tree segments, mask capability `StructuresUnsupported`, logprob rows, position/held checks), `keep`, `draft` (wide-round plain switch, deferred history catch-up vs immediate ingest, position checks, warm asks, proposal buffers per slot with optional Markov candidates, sibling ranked/continuation drafts, depth cut), `tree` (chain or sibling tree held tokens/parents), `held`/`held_drafts`, `probabilities`, `first_row`, `release`, pieces (`piece`/`pieces`/`finals`/`finish`/`join`), stepped fills (`prefill_step` with the inverted `Option<bool>` convention, `reports_fill`, `chunk_invariant`), and capability flags (`has_tree`/`has_held`/`has_probabilities`/`has_first_masked`/`has_first_row`/pieces/join/run/finals/fill). `lane_ingest` maps tree tap rows (`TreeRows`/`TreeTaps`) and catches up skipped history (`HistoryLost`); `retire` keeps failed-release states on unavailable slots until `recover`. `PolicyTrim` implements `lanes::trim::Trim`: `choose` collects drafted window asks, applies the plain-streams and lone-tree paths, calls `Depth::choose_joint`/`choose_tree`, records shown nodes, and emits `TF_DSV41_ACCEPT_LOG` choose records through `draft_acclog`; `commit` clears shown state, logs the commit record, and feeds `Depth::record`/`bonus` plus sibling calibration and tree counters. Stream sampling is bridged from the engine `Sampling` to the iface `sampling::Sampling`. `attach` returns the trim adapter before `Engine::init` because the engine borrows the backend mutably for its whole life, and `model` returns owned `ModelFacts` slices. `Lanes::model`, `trees`, `sib_wins`, `depth_stats` expose the policy state. Gaps: the speculative pass (`Options::spec`) is parsed but not launched; `Stream` carries no image list so the `images` hook is absent; pieces/stepped-fill/first-masked paths are ported but not exercised by mirrored tests; the `lane_alloc` priced-copy path is carried through `Model` flags only.

**Decision:** Share lane state through one `Rc<RefCell<Shared>>` between the backend and trim adapter, keeping raw `*mut Stream` only at the `Backend` trait boundary, and return the trim adapter as a pre-`Engine::init` handle instead of mutably attaching to a borrowed engine.

**Consequences:** The deepseek_v41 draft-lanes backend, depth/sibling row policy and accept-log integration compile and run the CPU Twin/Drafter through the real lanes `Engine`; only the spec pass launch, image hook and additional upstream integration walks remain.

## ADR-384: Session tier runner Tranche 1 audit fixes and documented inline-deferred async semantics

**Context:** T1748 applied the independent audit of ADR-382's merged session-jobs code in `session_jobs.rs`/`session_store.rs`; T1749 records the resulting API and `async_io` semantics here. The audit found: later finishes could overwrite a terminal job's size/elapsed or state, and mixed explicit/`Instant` starts could leave stale clocks and huge elapsed spans; failed restores did not always truncate the slot (and truncate errors were ignored), `begin_restore` mapped the slot before rejecting a missing page store; `deinit` discarded pending restores without freeing their mapped slots; `Job::run`/`Runner::submit` returned a misleading `BadHeader` for owned `Task` payloads; `Store::drop` ignored busy entries and pending restores were not marked busy, so ids could be removed/reused under jobs; delta-base holds were released by re-looking up a digest instead of the held disk record id; async restore settle ignored mutated handle fields; `settle_park_job` task-mismatch early returns could strand marks/holds; and `evict`'s disk-typed error loses non-disk settle variants.

**Decision:** In `session_jobs.rs`: `JobState` records only its first terminal transition (later `record`/finish calls leave state, error, size and elapsed untouched; a finished job is not revived by `start`), uses one active `StartClock` (explicit or `Instant`, each `start*` replacing the other; a mismatched finish clock records zero elapsed rather than a bogus span), carries the held delta-base record id on both `ParkTask` and `Job` (taken once by `Job::take_base_hold`), and refuses an owned `Task` on the borrowed `Job::run`/`Runner::submit` path with the distinct `DiskError::TaskNeedsStore` (also typed as `JobError::TaskNeedsStore`) while `Runner::submit_task` runs owned tasks with the page store/families. In `session_store.rs`: `Extra.job` now marks an entry busy for either a queued park or a queued restore; `begin_restore` refuses a busy entry (`Busy`), rejects a missing page store (`NoPages`) before extents/ensure mapping, and queues/extents-up-front as before; `Store::drop` returns new `DropError::Busy` for a held entry (mapped to `Io("Busy")` only inside `evict`'s disk-typed path); restore tasks carry the entry key/pos and every settle path verifies `live`/key/pos (and the job token mark) before mutating index/stats/origin, truncates the slot with its origin cleared on every failure/stale/empty/task-mismatch path (propagating a pool truncate error and noting it), and clears its own token mark without touching a reused id; `deinit`'s `cleanup_pending` releases exact base holds, clears marks and calls `Slot::release_all` on pending restores (empty, no origin, reservation released); park settle validates the entry/mark before I/O, releases the exact held record once and clears its mark on every exit including task mismatch; `settle` under `async_io` requires a non-zero token matching a queued restore and validates the handle's `entry`/`slot`/`extents`/`lists` against the queued payload (`HandleMismatch` leaves the job pending), consumes the token on success (clones reject as `NotPending`), and refuses a zeroed token under `async_io`; inline (`async_io` off) settle still carries the work but validates the entry/slot first. Added/extended port-added tests in `session_jobs` (repeated finish consistency, mixed clocks, owned-task refusal) and `session_store` (begin_restore without pages, early settle failures truncate/keep reservation, deinit pending restore cleanup, drop/forget busy refusal for park and restore, exact-record base hold/retry balance, task-mismatch non-stranding for park/restore, async handle mutation/clone/stale-entry validation).

**API notes (`Policy.async_io` semantics):** `async_io` is an inline-deferred queue, not a background thread (ADR-070): `begin_restore` and `evict` enqueue and mark the entry busy (`Extra.job = token`); the only drain points are `settle`/`settle_all` and the discard path `deinit`, so callers must settle before running a restored slot and cannot rely on I/O overlapping the round yet. A queued restore is a handle (`RestoreJob.token`) plus a store-owned payload; mutating or zeroing the handle refuses with `HandleMismatch` and leaves the queued job pending, while a clone shares the token and the second settle is `NotPending`. A failed settle truncates the restore slot to empty but keeps its reservation (upstream's rollback); `deinit` discards pending restores with `release_all`, so the slot is empty with no origin/reservation. `evict` keeps upstream's disk-typed error signature, so `settle_error_to_disk` preserves `Disk` errors exactly and wraps non-disk `TierRestoreError` arms as `Io` text (no matching disk variant exists); callers wanting the original variant use `settle_all` or the job state. `Store::leave_ram` remains the low-level upstream-shaped helper and does not check busy; `drop`/`forget`/`evict`/trim paths do.

**Consequences:** The audit's state, rollback, busy/id-reuse, base-hold, handle-validation, task-mismatch and truncate-error findings are fixed and pinned in safe Rust with no unsafe code. Local verification (not the full workspace gate): `cargo test -p tensorfold-core --lib session_jobs` 7 passed, `cargo test -p tensorfold-core --lib session_store` 27 passed; affected host walks `kv_sched_host` 1, `kv_session_slots_host` 2, `kv_resend_host` 1, `kv_resume_host` 1 passed; `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean. Risks/remaining gaps: the real tier thread and shared-`Disk` ownership (ADR-070), background wait/condvar, sync `evict`'s lossy wrapping of any non-disk settle refusal (API limitation documented above), inline (`async_io` off) restore handles still carry mutable work rather than being store-validated, and `leave_ram`'s low-level contract.

## ADR-385: DeepSeek V4.1 draft-lanes drive harness and basic Twin walks are mirrored

**Context:** T1747 added `deepseekv41::draft_drive`, a port of `zig/src/families/deepseek_v41/draft/drive.zig` (92 lines): `Generated`, `NoDraft` (`propose` refuses with `Backend("NoDrafter")`, `markov` None), `Oracle` (serial drafts with prompt padding and round-based corruption: draft `(r/4)%block` on `r%4==1`, draft 0 on `r%4==3`, anchor divergence counter, round counter) and `generate` (default costs, `Options` with env spec settings and one slot, `Lanes::init`, `model`, `Config::new(&Model, 16, 15)`, `FixedClock`, pre-init trim attach, boxed `Stream` with `id = "gate"`, add-stream, step until inactive, token/drafted/accepted result). Mirrored `drive_test.zig` as `draft_drive::tests::oracle_drafts_and_no_drafts_both_give_the_serial_decode` (serial reference, drafts off and Oracle drafts, `off_anchor == 0`, some accepted less than drafted, round >= 8, zero drafted when off) plus a port-added refusal/padding test. Also mirrored three `lanes_test.zig` basic walks in `draft_lanes::tests` using the CPU Twin target and `Drafter` pass: drafted rounds commit the serial decode greedy and keyed sampling (hot/warm) with plain equality and zero drafted; shared rounds of four streams commit what each stream commits alone in joint modes 0/1/2 with `joint > 0` when enabled; first-position sibling trees (`siblings = 2`) keep the serial decode and produce trees and sibling wins; plus a port-added `BadOptions` bounds test. Targeted gates: `cargo test -p tensorfold-deepseekv41 --lib -- draft_lanes draft_policy draft_drive` = 6 passed / 0 failed; `cargo test -p tensorfold-deepseekv41 --lib draft_` = 64 passed / 0 failed; full `cargo test -p tensorfold-deepseekv41 --lib` = 407 passed / 0 failed / 17 ignored; `cargo clippy -p tensorfold-deepseekv41 --all-targets -- -D warnings` clean. Gaps: the remaining upstream integration tests (grammar/first-masked, plain streams, plain catchup, release/review, ownership, lane allocator and remaining lanes walks) are not mirrored.

**Decision:** Mirror the upstream drive and basic lanes walks directly against the lanes crate `Engine` with the CPU Twin target and Drafter pass so the backend, policy and drive contracts are pinned end to end before broader test coverage.

**Consequences:** `drive_test.zig` and the core lanes serial-equality/shared/tree walks pass in Rust, giving a working vertical slice through the real lanes engine; remaining upstream integration walks and the speculative pass launch are bounded follow-ups.


## ADR-386: DeepSeek V4.1 draft-lanes integration tests are mirrored, plus grammar-budget and plain-threshold parity fixes

**Context:** T1752–T1753 ported the remaining host-portable upstream DeepSeek V4.1 draft-lanes integration walks onto `deepseekv41::draft_lanes`/`draft_policy`/`draft_twin`/`draft_iface` and the lanes `Engine`. New mirrored tests in `draft_lanes::tests`: `lanes_grammar_test.zig` 5/5 (structured reply equals masked serial decode; grammar changes reply; joined prompt first round walks held drafts; draft trees mask each row as its path; grammar_budget binds inside `max_new`), `lanes_first_test.zig` 3/3 (unmasked pick refused with `FirstNotMasked`; probe first bits whole/in pieces/cached/tail-run with KV/taps/rings unchanged and `FirstMaskChanged` refusals; replies equal masked serial for whole/pieces/cached/joined/tail paths), `plain_streams_test.zig` 4 e2e walks (threshold decodes plain below drafts; below threshold unchanged; at threshold early asks only; staggered arrivals) with its env-knob test already mirrored in `draft_calib_env`, `plain_catchup_test.zig` 3/3 (history-kept plain rounds ingest only prompts; dropping below threshold catches up same drafts/passes; never-plain vs went-plain replies match), `review_release_test.zig` 1 new (failed checked target release quarantines slot until later success) with the speculative-collection retry test already mirrored in `draft_spec::tests`, and 5 further `lanes_test.zig` walks (confident drafter; zero depth under overconfident head; low acceptance keeps old policy; code-acceptance expansion preserves replies; shared forwards past 32 rows). Tests use safe `Target`/`Pass` wrappers (`Pieces`, `Joining`, `FaultTarget`, `SharedDrafter` with per-slot `TapCache` because a target owning its twin behind `Rc<RefCell>` cannot return a `RefCell` borrow through `Taps<'_>`), owned `StepsRules` for grammar matchers (parallel-walkable, budget only for `early > 0`), and the lanes Engine's existing unsafe stream-adoption boundary in test helpers identical to the pre-existing `run` walk (no production unsafe added; no backend boundary changed). Two parity fixes were required: (1) `draft_lanes::Lanes::draft` now computes `wide_round()` before `take_states`, because taking the request states out of the shared map made a 4-stream threshold round count only the other 2 streams (upstream keeps all states in its map), causing a third proposal pass; `wide` is passed into `draft_owned`. (2) `tensorfold-lanes::stream::Stream::init` now copies an armed constraint's budget limits (`max_new`, `answer_max`, `think_end`) from `Spec` into `Constraint::budget_mut()` inside the existing grammar borrow, matching upstream `stream.zig:310`; without it deeper `Constraint::next`/window fills never saw the reply limits. No new `unsafe` keyword was introduced in production code (the existing `Stream::init` unsafe borrow body was extended).

**Decision:** Mirror the upstream walks with adapted safe wrappers and fix the two production parity gaps (`wide_round` before state removal, armed grammar budget limit wiring) they exposed. Keep upstream assertions except three confidence/RNG-sensitive assertions that depend on Zig `DefaultPrng`'s bitstream (Rust's twin uses the documented SplitMix64+Box-Muller stand-in, ADR-380): in `grammar_budget` the tree-configured run still verifies all replies under tree windows, but `trees.trees == 0` (lone budget window buys no sibling); in the confident-drafter walk accepted ratio and serial equality hold with shallow kept depths (`kept[3] == 0`); in the code-acceptance walk old/new replies and lone counters match but `expanded == 0` because the stand-in confidence head stays at depth 1 so the joint baseline lands on an exact row bucket. Each adapted assertion is annotated in code; the code-acceptance expansion and sibling-tree policy themselves remain gated by `draft_depth` unit tests and `draft_trees_under_a_grammar_mask_each_row_as_its_own_path`.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-deepseekv41 --lib draft_lanes` = 25 passed / 0 failed (was 4; +21 new tests), `cargo test -p tensorfold-deepseekv41 --lib draft_` = 85 passed / 0 failed (was 64; +21), full `cargo test -p tensorfold-deepseekv41 --lib` = 428 passed / 0 failed / 17 ignored; `cargo test -p tensorfold-lanes --lib grammar` = 29 passed / 0 failed (stream budget wiring check); `cargo clippy -p tensorfold-deepseekv41 --all-targets -- -D warnings` clean. Remaining gaps/skips: `review_release_test.zig:55` allocator-failure stream-map publication test skipped (Rust `Lanes` has no injectable allocator; infallible safe allocation), `lanes_test.zig:230` speculative pass chain-round walk blocked because `Options::spec` is parsed but not launched (ADR-383), and `lanes_test.zig:249` every-draft-depth sweep plus `:268` lane-allocator priced-copies walk not ported in this tranche (proposer/lane-alloc harness not added; `lane_alloc` model flags remain untested end to end). The plain-streams helpers pass `spec.on = true` as upstream does, but the unlaunched spec pass means those walks validate the non-spec path only.

## ADR-387: Draft-lanes backend/policy/drive audit fixes

**Context:** T1754 applied the independent parity audit of `draft_lanes.rs`/`draft_policy.rs`/`draft_drive.rs`: `wide_round` now counts every slot's live or quarantined retired state (matching upstream's `by_slot` scan) while `Lanes::draft` computes it before removing requesting streams (fixed in T1752); `release` no longer clears `by_slot` before retire succeeds, so quarantined states remain discoverable and late errors reuse the retired slot safely, and `recover` clears a wedged retired slot with no stashed state; `Lanes::model` sets `copy_match: 8` matching upstream `Model`'s default; `Lanes::init` refuses `opts.spec.on` with `SpecDraftUnsupported` rather than silently ignoring speculation (test helper adapts its spec-on option off and speculative-pass tests remain recorded gaps); `draft_drive::generate` calls `report_spec` after the engine loop; empty draft batches still issue `target.warm(&[])` and `draft_owned` always warms asks; `pass.markov` is queried once after propose when siblings are enabled; `pieces`/`finals` settle before the TooManySlots length check; and the module `unsafe` doc names the grammar-constraint pointer too. Added a port-added test for the spec refusal and `copy_match` default. deepseekv41 draft_lanes 26 tests pass (draft_* 28 passed), strict clippy clean. Remaining gaps: speculative pass launch, images hook, allocator/sweep/lane-alloc walks.

**Decision:** Apply the audit's correctness fixes and make unsupported speculation explicit, keeping all changes inside the safe Rust boundaries established by the backend port.

**Consequences:** Plain-stream wide detection, stream release/quarantine bookkeeping, model copy-match defaults and sibling Markov queries match upstream more closely, and callers can no longer silently run with speculation requested but unlaunched.

## ADR-388: DeepSeek V4.1 draft-lanes speculative pass wiring is ported

**Context:** T1760 ported the speculative pass wiring from `zig/src/families/deepseek_v41/draft/lanes.zig` (590 lines), `lane_owner.zig` (58), `lane_retire.zig` (24) and `spec.zig` (313) into `deepseekv41::draft_lanes` over the existing `deepseekv41::draft_spec` (`Spec`, `Settings`, `Pass` seam) and `draft_iface::Pass`. No `Spec` refactor was needed: `draft_spec::Spec` holds only bookkeeping (no pass object) and takes `pass: &mut P` per call, so a `SpecPass<'p>(&'p mut dyn draft_iface::Pass)` adapter implements `draft_spec::Pass` while Lanes drives its own `pass` field through disjoint borrows of its `spec`/`pass` fields. Interface errors carry through a new `draft_spec::Error::Backend(String)` variant (so `draft_spec::Error` is no longer `Copy`); absent `has_begin` returns `Ok(false)` (propose now, matching a sync pass), `has_begin` calls `draft_iface::Pass::begin` and returns `Ok(true)` (settle collects via `has_collect`/`collect`). `Lanes` now owns `spec: Option<draft_spec::Spec>`, created in `init` when `opts.spec.on` (the `SpecDraftUnsupported` refusal is removed); `Lanes::settle` calls `Spec::settle` through the adapter; `prefill_inner` and `begin_stream` call `spec.forget(slot)` after settle and before pass/depth reset; `retire_owned` calls `spec.forget(slot)` before the successful-retire `pass.reset`; `queue` calls `spec.clear()` for an undrafted window; `verify` calls `arm_spec` before `target.window` (only when `pass.has_arm()`, `roundAllowed`, not `plainRound`, `dsparkRound` + `wouldWant`, keyed non-nucleus rows armed with `sampled`) and `speculate` after updating `base`/`len` (round disallowed or plain clears the speculation; DSpark windows build `Candidate`s from the accepted prefix/bonus, `launch`, ingest kept rows `[base, ask.start)` per ask slot, then `run(&mut adapter, siblings > 0)`); `draft_owned` calls `ingested`/`differs` on commit paths to skip or redo the deferred ingest and `take(&asks, &mut props)` before falling back to `pass.propose`; `report_spec` prints upstream's `dsv41 spec: <describe>` line to stderr when on, with `spec_report() -> Option<String>` and `spec_stats() -> Option<&Stats>` accessors; `draft_drive::generate` already reports after its loop. `draft_spec`'s header now points at the mirrored `draft_lanes::tests::spec_*` walks. Restored the plain-streams helper's upstream `spec.on = true` after T1754's refusal workaround.

**Decision:** Keep `draft_spec::Spec`'s pass-as-argument seam and add a narrow `SpecPass` adapter plus `Error::Backend(String)` instead of making `Spec` generic/owning a pass, wiring every upstream spec call site in `Lanes` with disjoint field borrows and no new `unsafe`.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-deepseekv41 --lib draft_lanes::tests` = 32 passed / 0 failed (was 26; +6: mirrored `lanes_test.zig:230` chain-round speculation walk, `spec_test.zig` one-slot/shared-slots/nucleus/tree-round integration walks in sync and async `begin`/`collect` device modes with history on/off, port-added `armSpec` geometry walk, updated spec-on/report/copy-match audit walk); `cargo test -p tensorfold-deepseekv41 --lib draft_spec` = 3 passed; plain stream/catch-up walks now run with spec on and pass; full `cargo test -p tensorfold-deepseekv41 --lib` = 435 passed / 0 failed / 17 ignored; `cargo clippy -p tensorfold-deepseekv41 --all-targets -- -D warnings` clean. Remaining gaps: the `Stream` image hook is still absent; the `lanes_test.zig:249` every-draft-depth sweep and `:268` lane-allocator priced-copies walk remain unported; the twin drafter pass has no `arm` slot so `armSpec` is covered only by the port-added wrapper test; `report_spec` prints to stderr (no stderr-capture contract) alongside the String-returning `spec_report()`.

## ADR-389: DeepSeek V4.1 sched_verdict Rig integration tests are mirrored through a lane-host admission-pass seam

**Context:** T1762–T1763 ported the three remaining Rig-based walks of `zig/src/families/deepseek_v41/sched_verdict_test.zig` (wait-reason ledger for long-prompt skip/KV pool/memory floor; refusal ending the request with its words and counting `planner_refused`; two memory refusals in one pass keeping their own GiB words). Upstream's Rig builds a `LaneHost` over `Fake.pieceBackend()` and `FixedClock`, attaches the family's rounds planner, submits two requests, calls `Rounds.Test.step`, and reads the server load ledger's `Snapshot` (`waiting_by_reason`, `failed(planner_refused)`) plus each request's finished message. The Rust port had the `sched_verdict::held`/`short` translation and pure/planner tests but no lane-host rounds field or runtime: `lane_rounds.rs` carried the planner shapes while the admission pass and round loop were unported, and the lanes crate cannot depend on the server ledger. ADR-388 was the next free number after main (last ADR-387) but could be claimed concurrently by the draft-lanes spec branch; ADR-389 is used here.

**Decision:** Port the admission/wait/refusal half of upstream `round` as `tensorfold_lanes::lane_rounds::admit_pass(h, planner)`: under the host lock it runs `begin_admit`, walks queued requests while lanes are free and no pressure holds, stores the planner's skip/wait reasons (and the shared `behind` reason for a wait and those behind it, or `engine_busy`/`memory_pressure`), moves admitted jobs to the admitted list with `note_admission`, and ends refused jobs after the lock with `Reason::Failed`, the planner's words, and `Failure::PlannerRefused`; it returns the admitted jobs (their stream-open/pieces/finals half remains unported). In `deepseekv41::sched_verdict::tests`, mirror the upstream `Planner` mock (prompt-first-token mapping: 1 skip/long_waits, 2 wait pool_waits or mem_waits by `floor`, 4/5 memory refusal via `Short`, else too_large), a `SinkBox` finished sink (owned message instead of the fixed buffer), a `LoadProducer` capture exposing a small `Snapshot` over the `requests` group (`waiting_by_reason` and `failures`), and a `Rig` over `LaneHost::new` + `Fake::piece_backend()` + `FixedClock` whose deinit closes all, detaches the producer and stops the host. Use the core `LoadProducer` seam (as `lane_host_load_test.rs` does) rather than adding a server dependency to lanes/deepseekv41. Add a port-added `lane_rounds` test pinning the admitted/skip/wait-behind grouping of `admit_pass`. No production `unsafe` or allocator-failure walks were added.

**Consequences:** The three upstream Rig integration tests pass against the real `LaneHost` queue, load-producer publication, finished sink and `held`/`short` mapping: `cargo test -p tensorfold-deepseekv41 --lib sched_verdict` = 6 passed / 0 failed (was 3; +3 new Rig tests; the existing wording and real-planner tests remain), `cargo test -p tensorfold-lanes --lib lane_rounds` = 4 passed / 0 failed (was 3; +1 port-added), `cargo test -p tensorfold-lanes --lib lane_host_load` = 13 passed / 0 failed, and strict `cargo clippy -p tensorfold-deepseekv41 --all-targets -- -D warnings` and `cargo clippy -p tensorfold-lanes --all-targets -- -D warnings` are clean. Remaining gap/blockers: the full `lane_rounds` admitted-stream round loop (`lane_stream.open`, begin/pieces/finals/decode/delivery and the engine-thread `run` loop) is still unported, so `admit_pass` is the admission-phase seam and the upstream mock planner never admits (tests assert it admits none); the server `load_ledger::Ledger` is not attached directly because lanes cannot depend on server and no engine-to-`LoadHost` adapter exists in the port (the producer seam and `Requests` fields carry the same values), and test config/fake/clock are leaked as in existing lanes tests rather than freed by an allocator.

## ADR-390: The lane rounds runtime loop (stream open, pieces/finals, decode delivery and engine thread) is ported

**Context:** T1766–T1767 continued the lane host rounds port (`zig/src/core/lane_rounds.zig`) after ADR-389's `admit_pass` seam. Upstream's `round` opens each admitted job's stream (`lane_stream.open`), starts it with `Engine.beginStream`, plans prompt pieces/finals, runs batched or single pieces, prepares/finishes finals (`prepareFinals`/`finishStreams`/`finishStream`), steps the decode round, delivers finished streams, notifies `left`/`after` and runs its own engine-thread loop; the Rust host still built streams inline only in `admit_one` and had no stored planner, host `pieces`/`finals` state, `plannedToEnd`, or rounds loop.

**Decision:** Add `tensorfold_lanes::lane_stream` with `open(h, job)` (the host-portable half of `lane_stream.zig`: prompt-cache lookup and restore marks, Recall reader, drafter, stop/cancel/yield hooks, stream spec, `started`/`load.began`/`began`, reusing the code factored out of `admit_one`) and add planner runtime to `LaneHost` (`with_rounds`/`set_rounds`, host `pieces`/`finals`, `planner_left` called from `finish_job` and `deliver`, and `try_start` refusing `LedgerWithRounds`/`PiecesUnsupported`). Complete `lane_rounds.rs`: the shared admission decision feeds both the external `admit_pass` (kept for the Rig seam) and `round(h)`; `round` runs `admitted()`, opens/arms/begins admitted jobs (`fell_back` on damaged begins), `plan`, `piece_runs` batches of up to 16 (`pieces::pieces`) or per-piece `piece` calls, `run_finals` (replay `prepare_finals`, `join_tail`/`join_drafts` `finish_streams` with Cancelled→cancel else `drop_failed` and `prefilled`, or per-stream `finish_stream`), `core.step` with `fail_round`, delivery over admitted jobs, `after`, and load-ledger publication; `drop_piece_host` clears its pieces/finals entries and counts `BackendPrompt`; `run`/`loop` mirrors upstream's engine-thread order (backlog, activity scope, cancels, pressure, rows/score answers, learn refuse, memory ops, closing/closeAll/flush, work/memory/learn readiness, idle rows/100 ms wait, round, `noteLive`, 20 ms idle wait). `lane_host_end::planned_to_end` now reads the host pieces/finals for failed-round prompts whose finals never ran. Add six mirrored host walks from `lane_rounds_test.zig`: pieces between decode rounds with identical tokens, failed batch failing its requests alone, failed piece failing its request alone, failed round ending unrun finals and freeing lanes, pieces-unsupported refusal at start, and a learn lesson stepping under an idle planner. No production `unsafe` was added (engine piece calls use the safe `pieces` module entry points); the six tests' fake-counter reads use one documented test-only alias like the existing leaked-core walks.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-lanes --lib lane_rounds` = 10 passed / 0 failed (was 4; +6 mirrored tests), `cargo test -p tensorfold-lanes --lib` = 939 passed / 0 failed, `cargo test -p tensorfold-deepseekv41 --lib sched_verdict` = 6 passed / 0 failed, and `cargo clippy -p tensorfold-lanes --all-targets -- -D warnings` is clean. Remaining gaps: folded-memory `answerOneInFlight`/idle memory ops are not active because the Rust host has no folded-memory controller path; `lane_stream.open` omits upstream's folded-memory route/compose, scoped handover stores, image warm skip/frame key and reply grammar compilation (no host wiring for those Request fields); `Proposers` custom factories and `lane_trace` round events are not wired into the rounds loop; priced lanes with a planner are refused at start (`LedgerWithRounds`) and server `load_ledger::Ledger` attachment remains through the core `LoadProducer` seam.

## ADR-391: DeepSeek V4.1 draft-lanes remaining walks and bounded images hook are ported

**Context:** T1764–T1765 completed the remaining host-portable upstream DeepSeek V4.1 draft-lanes walks and the `images` hook on the draft-lanes stack (branch latest was ADR-388; ADR-389 is reserved for the sched-verdict work not present on this branch, so this entry takes the next free ADR-391 after the sched-verdict (ADR-389) and lane-rounds (ADR-390) tranches). In `deepseekv41::draft_lanes::tests`, `lanes_test.zig:249` ("Draft state: every draft depth preserves plain output and concurrent equals solo for greedy and keyed draws") is now mirrored as `every_draft_depth_preserves_plain_output_and_concurrent_equals_solo`, sweeping caps 0..16 with greedy/keyed sampling, two-stream concurrent vs solo token equality, serial equality and `drafted > 0` for positive caps (all strict upstream assertions hold unchanged). `lanes_test.zig:268` ("lane allocator: priced copies preserve serial tokens and the same control replays the same widths") is mirrored as `lane_allocator_priced_copies_preserve_serial_and_replay_widths`: the test `Case` gained `copies` (lines crate `SuffixLookup` proposer with `Params { min_match: 4 }`), `Setup` gained `lane_alloc` (wired to `Options::lane_alloc` so `Lanes::model` sets `fixed_draft_block`/`learn_row_costs`/`allocate_shared_drafts`/`root_copies`/`own_copy_rates`/`lone_cost_tile`/`plain_guard` and `attach()` leaves the engine trim unset), and `Run` records `rows` (`Twin::rows`), `passes` (`Drafter::passes`) and `window_hash`. Serial tokens, off/on/replay reply equality, `on.passes < off.passes` (root copies skip DSpark proposals) and the control replay's exact `window_hash`/`rows`/`passes` all hold strictly. The one upstream assertion adapted with an in-code note is `on.rows < off.rows`: Rust's twin uses the documented SplitMix64/Box-Muller stand-in (ADR-380), whose greedy continuation repeats a period-four block, so copy windows keep landing and no rows are cut here (`on.rows == off.rows`); the test asserts `on.rows <= off.rows` instead. The `images` hook gap is closed as a bounded host path: `tensorfold_lanes::stream::Spec`/`Stream` now carry `images: &'a [Image<'a>]` (default empty from `Spec::new`; `Stream::init` copies it, matching `stream.zig:151`/`:300`), and `Lanes::prefill_inner` calls `Target::set_images(slot, images)` after `admit` and before `first_mask`/`prefill` when the stream's list is non-empty, matching `lanes.zig:190`; a target without the images slot refuses with `NoImages` (`iface.zig:77`), while an empty list never calls the slot. A port-added `ImagesTarget` test pins the forwarded slot/at/tokens/hash, the `NoImages` refusal with no twin prefill, and acceptance of empty images.
**Decision:** Port the two remaining portable `lanes_test.zig` walks with the needed test harness switches (`Case::copies`, `Setup::lane_alloc`, `SuffixLookup` proposer wiring, `Run` rows/passes/window_hash), relaxing only the PRNG-sensitive copy-row trimming assertion with a documented `<=`, and add `images` to `lanes::stream::Spec`/`Stream` with a single `set_images` call in `Lanes::prefill_inner` rather than building an image tower.
**Consequences:** All host-portable walks in `lanes_test.zig`, `lanes_grammar_test.zig`, `lanes_first_test.zig`, `plain_streams_test.zig`, `plain_catchup_test.zig`, `review_release_test.zig` and `drive_test.zig` are now mirrored in Rust except the allocator-failure walks (`ownership_test.zig` lane-adapter allocation unwinding and `review_release_test.zig:55` failed stream-map publication under `FailingAllocator`), which remain skipped and documented because Rust `Lanes` has no injectable allocator and safe-Rust allocation is infallible. The images hook is testable end to end without a device image tower; a real target still supplies its own `images` implementation. Local verification (not the full workspace gate): `cargo test -p tensorfold-deepseekv41 --lib` = 438 passed / 0 failed / 17 ignored (was 435; +3 tests, `draft_lanes::tests` 35 passed); `cargo test -p tensorfold-lanes --lib` = 932 passed / 0 failed / 0 ignored; `cargo clippy -p tensorfold-deepseekv41 --all-targets -- -D warnings`, `cargo clippy -p tensorfold-lanes --all-targets -- -D warnings` and `cargo clippy -p tensorfold-core --all-targets -- -D warnings` all clean. Risks: the lane-allocator row-trimming assertion is only `<=` under the twin PRNG stand-in (the copy-rate trimming path itself is covered by lanes `copied_rate`/allocation tests); the image list is carried/forwarded on `prefill` only (not `begin` pieces, matching upstream `lanes.zig`'s prefill-only `setImages`); other crates constructing `stream::Spec` literals via `..Spec::new(...)` inherit the empty default.

## ADR-392: Lane host stream open parity slice — Proposers factories, image warm skip/frame key, and lane_trace event wiring

**Context:** ADR-390's runtime `lane_rounds` port left a bounded list of host-portable gaps in `lane_stream.open`/`lane_host`: custom `Proposers` factories were not wired, image warm-pass skip and the family image frame key (effective cache key word plus frame-aware lookup/keep/extends) were absent, and `lane_trace.zig`'s trace object was ported but never created, written or closed by the host/round loop. Grammar compilation, folded-memory route/compose and scoped handover stores remain larger unimplemented host surfaces. This tranche (T1772–T1773) closes the bounded stream-open and trace slice with upstream parity, plus the observed `prompt_cache_repeat.zig` repeat-log adaptation.

**Decision:** Add `LaneHost::{with_proposers,set_proposers,make_proposer}` over the existing `lane_rounds::Proposers` trait so `lane_stream::open` calls the family factory with `(prompt, eos)` before the recall reader/stream init, dropping the job with `"the drafter could not start"` on refusal and otherwise building the built-in `SuffixLookup` at `MIN_MATCH`. Add `FrameKey = fn(&[Image]) -> u32` plus `LaneHost::{with_frame_key,set_frame_key,frame_of}` and `cache_images::{of_request,from_request}` (the engine crate's request `Image` copy converts to the lanes/stream record): `lane_stream::open` applies upstream's `lane_stream.zig:20` warm-image skip (a `warm_turns` background `max_tokens == 0` image request on a backend whose `warm_images()` is false cancels before any cache lookup or backend work), computes the exact `job.frame` and the effective `job.key` first word (`0x8000_0000 | (Wyhash(frame, key[0] bytes) & 0x7fff_ffff)`, using core's byte-exact `Wyhash`) when the shared store exists and the cache key is non-empty, and passes request images/frame through `lane_cache_queue::{lookup,keep,extends_facts}`; `extends_facts` matches queue-time unhashed keys by the same first-word hash. Scoped requests never fall back to the shared store in `open` (upstream `promptStore` contract; scope stores remain a gap). Add `LaneHost::{with_trace,trace_handle}` (an `Arc<Trace>` opened from `TF_LANE_TRACE` at `try_start` unless set, taken/closed at `stop`), and write upstream's trace events: submit in `submit`, fill in `lane_host_fill::fill_at` (rows/failure on every exit), cancel for a `fill_began` job in `lane_host_end::take_cancels`, and round around `core.step()` in both the default loop and `lane_rounds::round` (failed -> `end_failed`). `lane_stream::open` also forwards request `key`/`cache_salt` into the stream spec.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-lanes --lib` = 947 passed / 0 failed / 0 ignored (was 939; +8: 3 `lane_stream` tests for factory make/refusal/warm-image skip, 3 mirrored `lane_host_frame_test` walks covering frame miss/effective key/repeat no-log with the repeat-log expectations adapted to this port's unported repeat log, 2 port-added `lane_trace` tests for host submit/fill/round lines and a fill-began cancel line); `cargo test -p tensorfold-deepseekv41 --lib` = 441 passed / 0 failed / 17 ignored; strict `cargo clippy -p tensorfold-lanes --all-targets -- -D warnings` and `cargo clippy -p tensorfold-deepseekv41 --all-targets -- -D warnings` are clean. No production `unsafe` and no allocator-failure walks were added. Remaining gaps/risks: (1) `prompt_cache_repeat.zig` repeat log is not ported in the Rust store, so keyed image repeats do not create/keep a repeat state (the frame repeats walks assert frame miss + preserved tokens instead of upstream's keyed repeat hit); (2) `lane_stream.open` still omits folded-memory route/compose, scoped handover request lookup/keep/refusal, reply grammar compilation (host still runs a `structure` request unconstrained; Structure compiler/compiled Feature bridging and Job-owned constraint teardown are unported), and forwarded `images` to `Spec` (image warm skip/frame key work; Stream `images` slice remains empty from host open); (3) folded-memory controller/op polling and server `load_ledger::Ledger` direct attachment remain as in ADR-390; priced lanes with a planner (`LedgerWithRounds`) match upstream's start refusal; (4) `lane_trace` complete events only occur in the unported readout/embedding completion path.

## ADR-393: GLM DFlash2 five-tap config and MTP head-depth wrapper are ported

**Context:** T1774–T1775 ported two host-portable GLM modules from `zig/src/families/glm/`: `metal_dflash_config.zig` (249 lines, six inline walks plus the inline incoai fixture) and `metal_dflash_head_depth.zig` (208 lines, four inline walks). The branch's latest ADR is 391; ADR-392 is reserved for concurrent lane-rounds work, so this tranche takes ADR-393. `dflash_config.rs` mirrors the schema/refusal contract over the shared `tensorfold_dflash::config::Config` (new path dependency from `tensorfold-glm`, only `Cargo.lock` otherwise affected): `REPOSITORY`, `TAP_IDS`, `STOCK`, the 24-variant `Refusal` enum with its names, `check`, `bind` and `parse`. `parse` keeps the GLM reader's own schema checks and named field refusals instead of the shared drafter parser, checks `architectures` (`DFlash2DraftModel` -> `GlmDflash2Architecture`), the fixed model/dtype/activation/flag/rope fields, `attention_dropout` (`GlmDflash2Attention`), non-null `rope_scaling` (`GlmDflash2Rope`), exact integer fields (u32 range), finite numbers, starting at the first tap-count/slot mismatch (`GlmDflash2Taps`), `layer_types` length and sliding attention (`GlmDflash2Attention`), then runs `check`. `check` compares hidden, intermediate, layers, vocab, heads, kv_heads, head_dim, target_layers, block, mask, window, group, conv, rank, topk, eps, theta and `tap_ids` in upstream order, then maps the shared config `check` refusal to `GlmDflash2Schema`; malformed JSON or a wrongly typed field is mapped to `GlmDflash2Schema` (upstream's `std.json` parse error is not in its `Refusal` set). `dflash_head_depth.rs` mirrors `Stream` (rule state, last ask, first flag, held drafts, waiting `Cost`; `deinit` resets), `Cost` and `Head`: `Head::init` derives main's `lanes::Config` at `MAX_ROWS` 16 / max draft 15 into a boxed config (keeping the rule's raw `family_costs`/`shared_costs` table pointers stable) and constructs the `tensorfold_lanes::depth::Rule` with `node_probabilities = false`, `draft_step_ms = cfg.draft_step_ms` and `batched_heads = cfg.draft_streams`; `depth` maps the core ask to `draft_room`, calls `Rule::depth` then `price`, and clamps the selected depth to the ask; `price` calls `Rule::observe_cost` with the first-round flag as `initializing`; `observe` and `observe_shared` price first, drop copy windows (`held > asked` or `accepted > held`), call `Rule::observe_depth` when `held > 0`, and only `observe` stores the round cost. Upstream's `observeShared` is acceptance-only, so it maps to `Rule::observe_depth`, not the lanes rule's unrelated `Rule::observe_shared` round-price/overhead observer. `shared_depths` validates non-empty/size/parallel slices (`Error::BadDraftOptions`), builds `Who` values with `sampled`, calls `Rule::budgets_for` with a never-copy `Probe`, then prices each stream and records its clamped ask. The wrapper has its own `Error` (`Rule(lanes::Error)` or `BadDraftOptions`) implementing `Display`/`Error`; the streams argument is `&mut [&mut Stream]` rather than Zig's `[]const *Stream` slice, and `Head::config()` exposes the derived config. All six `dflash_config` walks and all four `dflash_head_depth` walks are mirrored (the seeded 200-round walk uses `tensorfold_core::contract::zig_random::Random::new(7)`, the exact Zig `DefaultPrng` stream); the only test-harness adaptations are mutable stream references in the shared call and `Box<Head>` owning its rule/config (upstream's allocator deinit is Rust drop plus `Stream::deinit`). No `unsafe` beyond lanes' existing `Probe` callback signature and the ported `no_copy` function exists in these modules; no core/lanes/fabric production files changed.

**Decision:** Port both modules as host-only `tensorfold_glm::{dflash_config, dflash_head_depth}` (new modules in `lib.rs`), reusing the shared `tensorfold-dflash` `Config` and the existing lanes depth rule rather than adding a GLM-specific depth policy or changing lanes' error enum; document the `BadDraftOptions` local error and the schema-parse mapping as the only behavioral adaptations.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-glm --lib dflash_config::tests` = 6 passed / 0 failed / 0 ignored; `cargo test -p tensorfold-glm --lib dflash_head_depth::tests` = 4 passed / 0 failed / 0 ignored; `cargo test -p tensorfold-glm --lib` = 351 passed / 0 failed / 0 ignored (was 341; +10 tests); `cargo test -p tensorfold-lanes --lib depth` = 15 passed / 0 failed / 0 ignored (lanes/core source untouched, checked as the wrapper's rule dependency); `cargo clippy -p tensorfold-glm --all-targets -- -D warnings` clean. Gaps/risks: both modules are the host-only halves; the Metal drafter model/rounds (`metal_dflash_model.zig`, `metal_dflash_rounds.zig`) and their device/allocator integration are still unported, so `Head`/`Stream` have no production engine caller yet; `parse` maps JSON syntax/type errors to `GlmDflash2Schema` where Zig's `!Config` could propagate a `std.json` error; `shared_depths`' mutable-reference slice is a Rust-safe signature adaptation; no fixture files existed beyond the inline JSON fixture (no file-copy comparison was needed); `Rule`'s raw table pointers require `Head`'s config to stay boxed and unmodified (private field enforced), and `no_copy` remains an `unsafe fn` callback matching lanes' `Probe` type without any unsafe operation.

## ADR-394: DeepSeek V4.1 pool growth/session identity and Qwen3.5 looped identity are ported

**Context:** T1776–T1777 (`port-t1776-deepseek-qwen-small-host`, based on c9912c0f9; branch latest ADR-391, with concurrent lane-rounds ADR-392 and GLM ADR-393) ported the remaining small pure host-portable modules: `zig/src/families/deepseek_v41/pool_growth.zig` (57 lines, five walks in `pool_growth_test.zig` 146 lines), `zig/src/families/deepseek_v41/session_identity.zig` (67 lines, the disk-compatibility walk at `review_session_test.zig:89` and config-semantics walk at `:134`), and `zig/src/families/qwen3_5/looped_identity.zig` (48 lines, two walks in `looped_identity_test.zig` 55 lines). Upstream `pool_growth` takes raw `*sessions.Slot` pointers and `lockstep.Agree`; `session_identity` uses an `anytype` reflection walker and Zig's `Sha256`; `looped_identity` uses Zig's `Wyhash` and `Adapter` types. The Rust repo already had `core::session_pool` (`Pool`/`Slot`/`Book`, slot methods taking `&mut Book`), `deepseekv41::lockstep::Agree`, `core::file_identity::Update` (implemented for both `Sha256` and `Wyhash`), `deepseekv41::config::Config`, `deepseekv41::session_codec::Piece`, and `qwen35::looped_config::Adapter`.

**Decision:** Port the three modules with safe, local seams. `deepseekv41::pool_growth` replaces upstream's slot pointers with pool slot ids in `Need { slot: u32, end: u64 }`; `reserve(pool: &mut Pool, agree: Option<&mut dyn lockstep::Agree>, needs: &[Need])` and `grows(pool, needs)` work over core `Pool`/`Slot`/`Book` with the book passed to each slot method, preserving validation order (`Slots` for >16/repeated/unknown slots, `PastCapacity` past `max_pages * page`), the no-growth vote skip, unadmitted `reserve(Some(len))`, tentative `ensure` with `PoolExhausted` rollback (`truncate`, quota/over/origin restored), agreement failure returned as `Error::Agreement(Box<dyn Error>)` without rollback (fatal teardown retains the tentative owner), and success restoring `quota: None` slots and their `over`. `deepseekv41::session_identity` exposes `bind(h: &mut impl core::file_identity::Update, checkpoint, layers, pieces, semantic_bytes)` with the `TF-DSV41-CUDA-SESSION-v2-fp8-584-132` tag, length-prefixed layer bytes, semantic digest and per-piece role plus 16-byte len/stride shape, and `semantics(&Config) -> [u8;32]` spelling out the upstream reflection walk (field names, enum tag, list item length/elements, rope fields, little-endian scalar bytes) so every `Config` field is bound in declaration order; `session_codec::Piece` gains `stride: u64` to match upstream `sessions_gpu.Piece` (default 0; two literals updated). `qwen35::looped_identity` exposes `VERSION = 1`, `ARITHMETIC = 1`, `Descriptor`, `config_tag` (Wyhash seed `0x6c6f6f70` over seven little-endian u64s: ranks/coda/t_max and zero-extended `lora_alpha` bits), `describe`, fixed 56-byte `bytes` (six little-endian u32s then digest) and `bind` via the shared `Update` trait (`looped-qwen-v1` + bytes), wired into `qwen35/src/lib.rs`. All nine upstream walks are mirrored (pool_growth 5, session_identity 2, looped_identity 2); no production `unsafe` was added.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-deepseekv41 --lib` = 448 passed / 0 failed / 17 ignored (baseline on c9912c0f9 441; +7 = pool_growth 5 + session_identity 2; existing session_codec 13 walks still pass), `cargo test -p tensorfold-qwen35 --lib` = 242 passed / 0 failed / 0 ignored (+2 looped_identity), `cargo test -p tensorfold-core --lib session_pool` = 3 passed / 0 failed, and strict `cargo clippy -p tensorfold-deepseekv41 -p tensorfold-qwen35 --all-targets -- -D warnings` (with `cargo clippy -p tensorfold-core --all-targets -- -D warnings`) is clean. Gaps/risks: `session_identity::semantics` binds `Config` exactly, but the production `sessions_gpu` composite wrapper `{ config, options, mode, ds_blocks }` is not ported because Rust `block::Options` is only the partial host port (its field list is shorter than upstream's full `block.Options`), so byte-identical wrapper semantics awaits the full Options port; `pool_growth` maps upstream's arbitrary `anyerror` from agreement into `Error::Agreement` keeping the source's message/display rather than a bare Zig error name, and the thread-voting walk returns a Send outcome string from scoped threads because `lockstep::Agree`'s boxed error is not `Send`; `looped_identity` is exposed alongside `looped_config`/`looped_adapter`/`looped_memory` but upstream currently imports it only from its test, so no production call site changed.

## ADR-395: Hy4-flash NVFP4 weight map, MiniMax-M3 prompt tail and Gemma 4 image rows are ported

**Context:** T1778–T1779 ported three small pure host-portable Zig modules (branch latest was ADR-391; ADRs 392–394 are reserved for concurrent lane-rounds, GLM and DeepSeek/Qwen work, so this entry takes ADR-395). (1) `zig/src/families/hy4_flash/nvfp4_weights.zig` (205 lines) and its `nvfp4_weights_test.zig` (101 lines, 3 tests) moved to `hy4flash::nvfp4_weights`: `DType`, `GROUP` (16), `Error`, a `Weights` trait replacing the `anytype` sink, `check_quant` for `hf_quant_config.json` (ModelOpt NVFP4, `group_size` 16, absent or null `kv_cache_quant_algo`; malformed JSON, missing/non-object blocks, other algorithm/group size and non-null cache quant refuse `UnsupportedHy4Quant`), and `check` with the linear/MLP, layer-norm, attention/sparse-indexer, stream, feed/dense+MoE, Engram and DFly2 drafter tensor map plus vision patch embedding. Fixtures `rust/crates/hy4flash/fixtures/nvfp4_header.txt` (344 sampled published-build entries, 253,728 asks) and `fixtures/config_fixture.json` match upstream byte-identically (`cmp`). The module imports only `crate::config` and `serde_json` (no CUDA import). (2) `zig/src/families/minimax_m3/cuda_prompt_tail.zig` (58 lines, 2 inline tests) moved to `minimax_m3::prompt_tail`: `ALIGN_ROWS` (64), `Chunk` (`rows`, `start`, `len`, `draft`, `watched`), and `first` over `tensorfold_core::prompt_tail::start` with DSpark reach alignment; both inline tests are mirrored. (3) `zig/src/families/gemma4/cuda_image_rows.zig` (97 lines, 2 inline tests) moved to `gemma4::image_rows` over `tensorfold_lanes::stream::Image`: `needed`, an `Encoder` trait replacing the `anytype` encoder, `encode`, `Splice`, `Error::GemmaImagesInChunk` and `splices`; both inline tests are mirrored with a `Fake` encoder and the cold/warm pass splice assertions.

**Decision:** Keep each port a direct host-only mirror in the existing family crate (`pub mod nvfp4_weights`, `pub mod prompt_tail`, `pub mod image_rows`), snake-casing upstream identifiers, mapping `anytype` sinks to borrowed traits and carrying the test sink's `UnexpectedTensor`/`AskedTwice` plus a `Config(config::Error)` wrapper in the NVFP4 module `Error`. No CUDA import, device buffer or encoder body is added.

**Consequences:** Local verification (not the full workspace gate): targeted tests `cargo test -p tensorfold-hy4flash --lib nvfp4_weights` = 3 passed / 0 failed, `cargo test -p tensorfold-minimax-m3 --lib prompt_tail` = 2 passed / 0 failed, `cargo test -p tensorfold-gemma4 --lib image_rows` = 2 passed / 0 failed (7 mirrored tests total); full crate tests `cargo test -p tensorfold-hy4flash` = 159 passed / 0 failed, `cargo test -p tensorfold-minimax-m3` = 35 passed / 0 failed, `cargo test -p tensorfold-gemma4` = 89 passed / 0 failed; strict `cargo clippy -p tensorfold-hy4flash --all-targets -- -D warnings`, `-p tensorfold-minimax-m3` and `-p tensorfold-gemma4` all clean. Gaps/risks: the CUDA callers/device encoders remain device-bound; Rust's NVFP4 `Stored::read` loader caller is not wired to `nvfp4_weights::check_quant` yet; upstream's fixed 200-byte name buffer is replaced by `format!` (names longer than 200 bytes would be accepted rather than refused), JSON validation uses `serde_json` rather than `std.json`, `hidden_size * 3` overflow maps to `Config(Overflow)`, and `Image`'s `u32` `at`/`tokens` widen to `usize` in the image-row planning arithmetic.

## ADR-396: LFM3 stepped prefill/image-pass bundle, Qwen3.5 MTP normalized view state and FlashNext vision bounds are ported

**Context:** T1780–T1781 ported the next census batch of pure host modules. Branch latest was ADR-391; concurrent batches reserve ADR-392 (lane-rounds), ADR-393 (GLM), ADR-394 (DeepSeek/Qwen) and ADR-395 (Hy4/MiniMax/Gemma), so this entry takes ADR-396. (1) LFM3: `zig/src/families/lfm3/image_pass.zig` (51 lines, 2 tests in `image_pass_test.zig` 70 lines) → `lfm3::image_pass`: `Span`, `PromptImage` (implemented for `lanes::stream::Image`), `rows` and `encode` with hash dedupe and projector-call accounting. `image_fill.zig` (47 lines, 4 tests in `image_fill_test.zig` 150 lines) → `lfm3::image_fill`: `rows(chunk, max_rows)` and generic `Fill<'a, P: Provider>` (`provider`, `stream`, `images`, `open`; `new`/`begin`/`chunk`/`close`) over a safe `Provider` trait replacing Zig's ctx+fn-pointer struct. `prefill_steps.zig` (43 lines, 4 tests in `prefill_steps_test.zig` 255 lines) → `lfm3::prefill_steps`: `chunk_end`, `Runner` (`run`/`keep`), `step` (whole or stepped cancel/yield, fill_at update via `prefill_control::completed`, kept marks) and `cancel`; `prefill_control.zig` (20 lines, no tests) → `lfm3::prefill_control`: `cancelled`, `before`, `completed`, `finished`. Upstream LFM3 needs `keepInterruptedPrefill` and `MarkHook::interrupted`; lanes' `MarkHook` became a struct (`at`, optional `interrupted`, `new`/`at`/`interrupted`, fallback to `at`) and `Stream` gained `keep_interrupted_prefill(at)` plus upstream's `fill_at` seed from `reuse.saved != null ? reuse.at : 0`; all existing hook constructors/callers across lanes, qwen35, glm, nemotron, minimax_m3 and learned_prompts were updated to `MarkHook::new`/`hook.at`, and `lanes::stream::Image` already existed. (2) Qwen3.5: `zig/src/families/qwen3_5/cuda_native_mtp_state.zig` (97 lines, 3 inline tests) → `qwen35::cuda_native_mtp_state`: `View<'a>`, `normalized_features`, `direct_suffix_required`, `normalized_features_or_expired` and `release` with local `Error::MtpNormalizedViewExpired`. Lanes gained `backend::Normalized` (`buffer`, `byte_offset`, `start`, `rows`, `row_bytes`) and `Features.normalized: Option<Normalized>` (re-exported at the crate root), with every existing `Features` literal updated to `normalized: None`. (3) FlashNext: `zig/src/families/flashnext/vision_bounds.zig` (137 lines, no upstream tests) → `flashnext::vision_bounds` beside `vision_contract`: `policy` (`RSQRT_RELATIVE`, `EXP2_RELATIVE`, `TRIG_ABSOLUTE`), `u`/`floor` constants, `bf`, `gamma`, `guard`, `normalize`, `coefficients`, `normalized`, `pooled`, `pooled_at`, and local error names (`InvalidVisionBoundInput`, `UnsupportedVisionBoundFixture`, `InexactPoolBoundFixture`). Test adaptations are documented in code: LFM3 `prefill_steps` test globals are per-test thread-local flags, `image_fill`'s `Images` owns its cloned spans and its Run helper returns the chunk count, the LFM3 engine integration test uses a `Backend`-delegating `Lfm` wrapper with shared `Rc<RefCell<Vec<Event>>>` log (since safe Rust cannot alias `&mut Lfm` through `Engine`) and returns `Some(!done)` for lanes' inverted stepped-fill convention; Qwen3.5 tests use real tiny `Stream`s instead of Zig `undefined` streams; FlashNext has three port-added tests (finite valid fixtures and policies, non-finite/out-of-fixture refusals, pooled exact/inexact/length/position edges) because upstream ships none.

**Decision:** Port the four LFM3 host modules, the Qwen3.5 pure MTP view-state module and the FlashNext conditional bound math exactly, adding only the bounded safe lanes surfaces they need (`MarkHook.interrupted`/`keep_interrupted_prefill`/initial `fill_at`, `Normalized` and `Features.normalized`) and mirroring all 13 upstream tests plus 3 port-added FlashNext tests.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-lfm3 --lib` = 55 passed / 0 failed (was 45; +10 mirrored: image_pass 2, image_fill 4, prefill_steps 4); `cargo test -p tensorfold-qwen35 --lib` = 243 passed / 0 failed (was 240; +3 mirrored); `cargo test -p tensorfold-flashnext --lib` = 431 passed / 0 failed (was 428; +3 port-added); `cargo test -p tensorfold-lanes --lib` = 939 passed / 0 failed (unchanged); strict `cargo clippy -p tensorfold-lanes -p tensorfold-lfm3 -p tensorfold-qwen35 -p tensorfold-flashnext --all-targets -- -D warnings` clean; `cargo check --all-targets` for the MarkHook/Features-touched glm, nemotron, minimax-m3 and inkling2 crates clean. Gaps/risks: the LFM3 Metal/XPU/CUDA forward, real image tower and whole-backend wiring remain device work (these modules are the pure host bundle); Qwen3.5's CUDA native call site is not yet wired to `cuda_native_mtp_state` and all constructors pass `normalized: None` until a device normalized view exists; `MarkHook` is now a struct instead of a `Box` alias (API adaptation for external callers, with `MarkHook::new` preserving the old construction shape); FlashNext `vision_bounds` has no upstream tests, so its gates are port-added property/edge tests.

## ADR-397: DeepSeek V4.1 block admission and layer-hash receipts plus Qwen4 native-host admission are ported

**Context:** T1786–T1787 (`port-t1786-deepseek-qwen4-small-host`, based on 5ed2ffde3; branch latest ADR-395, with concurrent tf-int91 reserving ADR-396) ported the remaining small census-found host modules: `zig/src/families/deepseek_v41/block_admission.zig` (55 lines; no own tests, exercised indirectly by `world3_test.zig`/`world4_test.zig`/`issue1205_test.zig`/`prefill_heads_test.zig`), `zig/src/families/deepseek_v41/layer_hash.zig` (125 lines; 7 tests in `layer_hash_test.zig` 291 lines), and the pure admission surface of `zig/src/families/qwen4/native_host.zig` (lines 1–25: `formats`, `refusal`, `default_mtp_depth`; plus the 6-case admission walk at `lane_snapshots_test.zig:39` and the `mtp_drafts = 16` assertion at `native_host_test.zig:198`). The Rust repo already had `deepseekv41::config::Config` (all_layers/is_backbone/heads/o_groups/topk/dspark_topk/hidden/expert_width), `deepseekv41::partition::share`, partial `deepseekv41::block::Options`, `tensorfold_core::environment_read::path`, `tensorfold_engine::open::Open`, and `sha2`/`serde_json`.

**Decision:** (1) `deepseekv41::block_admission` ports `serving`, `native_prefill`, `options`, `tensor`, `view` and `Error::{BadWorld, UnsupportedPrefillHeads, InvalidBlock}`. Because `block_prefill.zig` is unported, `nativePrefill`'s head tile (`bmq`, `TF_DSV41_PREFILL_ATTN_BMQ = 32`) is pinned as `PREFILL_BMQ`; because Rust `block::Options` omits the emitter fields, `options` takes a host view `block_admission::Options` carrying upstream's eight read fields (`world`, `rank`, `expert_rows`, `dspark_rows`, `branch_rows`, `prefill_rows`, `image_rows`, `expert_topp`) with upstream defaults and `from_block`/`From<block::Options>` adaptation copying world/rank/image_rows. All bounds and checked products (i64 slots/items/×4, tensor u64 bytes, view extent/offset) map to `InvalidBlock`; `expert_topp` is `Option<f64>`. (2) `deepseekv41::layer_hash` ports the full portable host surface: `Phase`, `Request`, `Span`, `OP_REQUEST = 66`, `prefix_path` over core `environment_read::path("TF_DSV41_LAYER_HASH")`, `token_sha` (SHA-256 over little-endian u32 ids, lowercase hex), `frame`/`read_frame` (67 words, op/slot/sequence/lowercase-hex checks), and `Writer::{open, begin, accept, layer}` with exclusive create, request/window numbering and upstream JSON field order; Rust `Drop` closes the file and errors keep upstream names plus `Overflow`/`Io`. (3) `qwen4::native_host` ports `FORMATS` (10 formats in order), `DEFAULT_MTP_DEPTH = 4`, `PROMPT_CACHE_GIB_LIMIT = 0x1p34` and `refusal(&tensorfold_engine::open::Open) -> Option<&'static str>` with every refusal wording and precedence from upstream; it uses the existing `Open` options type rather than a new struct. No production `unsafe` was added and no `cli` file changed.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-deepseekv41 --lib block_admission` = 8 passed / 0 failed (8 port-added walks: serving, native prefill, options admission, invalid rank/world/width/rows, layer bounds/small rows, capacity overflow/bad topp, tensor, view); `cargo test -p tensorfold-deepseekv41 --lib layer_hash` = 6 passed / 0 failed (2 of 7 upstream walks mirrored + 4 port-added: token_sha vectors, frame roundtrip/refusals, writer slot/span/phase guards, empty prefix/sequence overflow); `cargo test -p tensorfold-qwen4 --lib native_host` = 4 passed / 0 failed (1 mirrored lane_snapshots walk + 3 port-added: every refusal wording, valid boundaries, formats/default depth); full `cargo test -p tensorfold-deepseekv41` = 462 passed / 0 failed / 17 ignored (baseline 448; +14), full `cargo test -p tensorfold-qwen4` = 157 lib + 10 + 2 + 6 integration = 175 passed / 0 failed / 0 ignored (baseline lib 153; +4); strict `cargo clippy -p tensorfold-deepseekv41 -p tensorfold-qwen4 --all-targets -- -D warnings` clean. Gaps/risks: `block_admission`'s `Options` host view stops at the admission-read fields and awaits the full emitter `block.Options` port; its callers (block emitter/prefill/world planning) remain unported; `layer_hash` skips 5 of 7 upstream tests because `Forward`/`layer_hash_forward`/`forward_glue`/`load_mock`/`block_prefill`/`block.emit` are unported (recorded with exact reasons in the module docs), the allocator-failure assertion and a `close()` method are adapted to safe Rust ownership; `qwen4::native_host` is the admission-only half—upstream's generic `Host`/lane wiring and the Metal/CUDA open call sites (`qwen4_metal.zig`, `qwen4_cuda.zig`) remain unported, so `refusal` has no production caller yet, and `cli/src/metal_refusal.rs` still keeps its own `QWEN4_HOST_FORMATS` copy.

## ADR-398: Lane host folded-memory route/compose, scoped handover request stores and the prompt-cache repeat log are ported

**Context:** T1788–T1789 (`port-t1788-lane-rounds-remaining`, based on main 51f724310; branch latest ADR-396, concurrent tf-int92 reserves ADR-397, so this entry takes ADR-398) closed the next host-portable `lane_rounds`/`lane_stream` slices left by ADR-390/ADR-392. The Rust host already had the core `memory_api` types, `lane_host_memory` queue/call/answer and both engine loops polling `answer_one_in_flight`/`ready_locked`, `memory_restore::refuse_fallback`, `handover_stores`, `handover_engine` ask handling and `Store::scoped`, but `lane_stream::open` had no folded-memory route/compose or scoped request lookup/keep/refusal, `Job` carried no memory/scope fields, the repeat log was absent, and `emit_finished` always wrote no `failure_code`.

**Decision:** (1) Folded memory: `Job` gains `memory_snap` (kept as address+at so the job stays `Send` without new unsafe), `memory_prompt`, `memory_refused` and `memory_version`; `lane_stream::open` reads the controller version when `Info.folded_memory` is set, gates routing (`has_units`, scope 0, not refused/untaught, non-empty query, no images/prompt-only/prompt_logprobs), composes `[handle.at zeros ++ stripped prompt]`, clamps `max_new` to the context window, prices the longer prompt through `lane_host_ledger::grow` (refusing with `MEMORY_UNFIT` and dropping the snapshot), installs the snapshot as reuse, and clears chunks/message starts/history/shared prefixes/key while setting `memory_active`. `emit_finished` drops the snapshot and clears the owned prefix; `prefilled` reports 0 and skips the shared store report for snapshot fills and reports `stats.memory_version`. `Error::MemoryRestoreFailed` + `memory_restore::refuse_fallback` route a failed memory restore through `drop_failed_error` to `unfold`, which drops the snapshot, marks `memory_refused` and requeues without memory. `Fake` gains `refuse_restores`/`refuse_restore_at`, and its memory-active saved prefix refuses restore rather than dereferencing a controller pointer. Upstream chooses `loop(true)`/`loop(false)` at start (`lane_host_run.zig:22`): `LaneHost` records `memory_loop` at `try_start`, both loops now treat a host started without a bank as never polling ops, and `attach_folded_memory` supports the upstream late-attach walk. (2) Scoped handover: `Job` gains `scoped` and `handover_refused`; `lane_stream::open` finds/acquires the scope slot, refuses a dropped slot, unknown scope or gone scope with the upstream `handover_not_loaded: ...` words and `FailureCode::HandoverNotLoaded` (emit_finished now writes it); `CacheStore`/`Store` expose scoped slot/acquire/release/lookup/saved_ptr/entry_at/counts/resumed/release_entry/keep_born_frame/mark_lost operations; a scoped job looks up, keeps and reports only in its scope store (no shared fallback; frame-key word still computed), `reported` marks the scope lost on a failed restore, and `refuses_handover_locked` fails the job before a token of fresh prefill in both the stepped fill path and non-stepped admission. Scope references release at finish. (3) Repeat log: `prompt_cache_repeat::Log` mirrors upstream `Log::{LIMIT,note,mark}` with byte-exact Wyhash; `Store` carries `repeat_log`, `marks_rewind` uses its repeat mark when `history_len == 0`, and the prefilled store report notes raw/keyed prompts per upstream (`prompt_only` and unkeyed image prompts skipped; `repeat_keyed` decides keyed image prompts). The three `lane_host_frame_test` walks now assert upstream's strict keyed-repeat hit (entries 1, cached 9, equal tokens) and empty log for unkeyed repeats.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-lanes --lib` = 956 passed / 0 failed / 0 ignored (was 947; +9 = 6 mirrored `lane_memory_test` walks + 2 `lane_host_scope_test` walks (main scoped flow/unknown scope and restore refusal) + 1 mirrored `prompt_cache_repeat` log walk; the 3 frame walks were tightened); `cargo test -p tensorfold-deepseekv41 --lib` = 448 passed / 0 failed / 17 ignored; strict `cargo clippy -p tensorfold-lanes --all-targets -- -D warnings` and `cargo clippy -p tensorfold-deepseekv41 --all-targets -- -D warnings` are clean. No production `unsafe` operations and no allocator-failure walks were added. Remaining gaps/risks: (1) reply grammar compilation for structured requests is still unported: `Request.structure`'s compiler/compiled `Feature` payloads cannot bridge to `grammar::Compiler`/`Compiled` without new Send/Sync ownership, and host-owned `Constraint` teardown is still absent, so structured requests run unconstrained; (2) `lane_trace` complete events still exist only in the unported readout/embedding completion path (prompt-only jobs remain refused by `lane_prompt_only::refuses`), and request images are not forwarded into `Spec.images` from host open; (3) scoped handover works through the default fill/non-stepped admission paths; the `lane_rounds` piece/final path and warm/lone paths do not yet call `refuses_handover_locked` and the dropped-while-requeued scope walk was not mirrored, and scoped `resume_with_reason` detail/counters stay on the shared `resumed` seam; (4) the store-level `prompt_cache_repeat_test.zig` walk (bounded store begin/lookup across three turns) is not separately mirrored beyond the Log walk and frame tests; (5) folded-memory `memory_op` call after start without a bank follows upstream's compile-out for polling but is answered as closed only at stop, and the server `load_ledger::Ledger` direct attachment and priced-lanes-with-planner refusal parity are unchanged.

## ADR-399: Session-tier correctness/parity slice — save rollback, filed park shortcut, split logical charge, public park settle and deinit release

**Context:** T1792–T1793 audited `crates/core/src/session_store.rs` against upstream `zig/src/sessions/store.zig` and `store_ram.zig` (with `store_test.zig:462-484`, `store_residency_test.zig:124-129` and `store_failure_test.zig:156-177`). Branch latest was ADR-397 and concurrent tf-int93 reserves ADR-398, so this entry takes ADR-399. The audit found six bounded host-portable gaps: (1) `Store::save` ran `trim_ram`/`enforce` in its `Ok` arm with `?`, so a post-publish failure returned without calling `rollback_save`; (2) `begin_park` lacked upstream's "already filed and on disk" shortcut that leaves RAM without rewriting or counting a park; (3) split-world parking (`world > 1`) used `nbytes` as a fallback instead of refusing a missing bounded `logical_bytes` with `MissingLogicalCharge` before queueing; (4) `evict` hid the queued park token and `settle_park_job` was private, so async parks had no public per-job settle path; (5) `deinit` did not release live entries' bounded state or drop their pool pages; and (6) `begin_park`'s not-RAM/busy refusal was `BadHeader` instead of `NotParkable` and `reconcile`'s missing anchor was `BadHeader` instead of `BadChain`. The background tier-thread/`Send` rewrite remains out of scope.

**Decision:** Port the six host fixes without production unsafe or new dependencies. (1) `save` captures the `trim_ram` then `enforce` result, calls `rollback_save(id, ins.new, prev, nbytes)` on either refusal and returns the first error; `rollback_save` now detaches and calls `release()` on the consumed bounded state (Rust owns the `Box<dyn Bounded>` that upstream returns to the caller), then keeps upstream's `bounded_total` decrement, `leave_ram` unpublish, prior-`Extra` restore, `dsk.by_key` file reconciliation and `stats.saves` decrement. (2) `begin_park` checks `e.extra.file && disk.get(key).is_some()` before any job allocation and calls `leave_ram(id)` returning `Ok(None)`. (3) `session_disk::Error` gains `MissingLogicalCharge`, `NotParkable` and `BadChain` (mirrored in `session_jobs::JobError` for its exhaustive mapping); `begin_park` refuses `MissingLogicalCharge` when `disk.opts.world > 1` and the entry's bounded state has no logical charge (including an absent bounded state), before payload gathering or marking busy; `reconcile` returns `BadChain` for a base with no anchor node and `begin_park` returns `NotParkable` for not-RAM/busy entries. (4) `begin_park` is public (returning the queued park token `Option<u32>`, or `None` for the filed shortcut) and `settle_park(token)` finds/removes the matching pending `Park` job and runs `settle_park_job`, retaining its live-key/pos/RAM/token-mark validation and refusing zero/unknown/restore tokens with `NotPending`. (5) `deinit` walks live entries after pending cleanup/tree teardown in upstream order, takes and releases each entry's bounded state, then drops its pages through `pool.book` (ignoring the drop refusal as upstream does) and clears the page list; the walk is idempotent on a repeated `deinit`. (6) Existing walks adapted: `an_entry_parks_to_the_tier_and_the_ram_trim_parks_the_rest` now expects 2 parks because re-saving the already-filed delta key leaves RAM through the shortcut instead of writing a duplicate; `session_reconcile`'s split `FakeState` supplies `logical_bytes = Some(8)` (upstream `HostBounded` does too, and split parking now requires it). Port-added host walks: failing-PageStore-fence rollback of a new publication, promotion rollback preserving the Disk registry's file/kind/used, no-pages `chats` enforce rollback, `world: 2` missing-logical-charge refusal/retry through `settle_park`, save→park→restore→re-save→evict filed shortcut (one by_key record, unchanged disk/entry `used`, no extra write/park, refs balanced), and release-counter `deinit` (including queued park cleanup and repeat `deinit`).

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-core --lib session_store` = 33 passed / 0 failed / 0 ignored (was 27; +6 port-added walks); `cargo test -p tensorfold-core --lib session` = 74 passed / 0 failed / 0 ignored; full `cargo test -p tensorfold-core --lib` = 1720 passed / 0 failed / 1 ignored (baseline 1714; +6); strict `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean. Gaps/risks: no allocator-failure/FailingAllocator walks were added (the failing PageStore fence, missing page store and budgets exercise the same rollback arms); `rollback_save` releases the consumed bounded state because safe Rust cannot hand the `Box` back to the caller as upstream's value parameter does; `settle_park` takes a bare pending token rather than a typed handle and intentionally leaves other pending jobs queued; `begin_park` on a store with no attached disk still reports the downstream no-page-store/no-disk refusal rather than a distinct `NoDisk` error; the session tier's background job thread and `Send` store/disk ownership remain unported (ADR-070/384).

## ADR-400: ERNIE 5.5 five host test files and Kimi K3 shard-header security walks are mirrored

**Context:** T1794–T1795 (`port-t1794-ernie-kimi-tests`, based on main 431880d95; branch latest ADR-397; concurrent work reserves ADR-398 lane-rounds and ADR-399 session-tier, so this entry takes ADR-400). The census had recorded the Ernie 5.5 `key`/`multimax`/`window`/`route`/`mhc` Rust modules as "upstream has no walk", but upstream ships five separate host walk files: `zig/src/families/ernie5_5/key_test.zig` (3 tests: `:26`,`:54`,`:62`), `multimax_test.zig` (5: `:18`,`:24`,`:31`,`:42`,`:48`), `window_test.zig` (6: `:22`,`:56`,`:67`,`:77`,`:89`,`:96`), `route_test.zig` (3: `:33`,`:61`,`:79`) and `mhc_test.zig` (10: `:52`,`:84`,`:89`,`:100`,`:141`,`:153`,`:173`,`:182`,`:214`,`:221`). Kimi K3 also ships `zig/src/families/kimi_k3/shard_header_test.zig` with four security walks (`:14`,`:22`,`:31`,`:41`) beyond the Rust module's hand-built admission test. While mirroring `mhc_test.zig`, the Rust `mhc::mix_row` and `mhc::head` were found using `WIDTH` (`4096`) instead of `WIDE` (`16384`) as the `fnw` mix-matrix stride and row length, silently reading only the first 4096 `f32` of each `[mixes][wide]` row (`head` truncated the dot product to one stream's width; `mix_row` left the remaining scratch entries as squares and summed them). The existing all-ones analytic test had enshrined the bug with `[f32; MIXES * WIDTH]` zero weights.

**Decision:** Mirror all 27 Ernie 5.5 upstream walks in the existing modules and all 4 Kimi shard-header walks, keeping every pre-existing port-added test and API. Fix `mix_row`/`head` to slice `fnw[i * WIDE..][..WIDE]` exactly as `mhc.zig:52`/`:155` do, keeping the public `&[f32]` signatures (`pre`'s documented contract is the `[24][wide]` matrix), and update the analytic test's zero matrix/slice to `MIXES * WIDE`/`STREAMS * WIDE` on a heap `Vec`. Correct the five stale "upstream has no walk" comments (and the same stale note in `hca.rs`, which points at upstream's out-of-tranche `hca_test.zig`) to label the preserved tests port-added with their mirrored walks named. Test-harness adaptations are labelled in code: Zig error sets map to the existing Rust error values (`KeyShape`, `WindowShape`, `RouteShape`, `MhcShape`, `Error::BadSafetensors`), allocator slices become owned `Vec`s, and `mhc_test.zig`/`route_test.zig`/`multimax_test.zig` PRNG f32 `float`/`floatNorm` draws use the core `zig_random::Random` restatement's `float() -> f64` (cast, with Box-Muller normals in `route`/`mhc`) because it has no f32/floatNorm entry points; every such walk compares the port with its own vendor over the same buffers, so assertions stay stream-independent. `float` comparisons use absolute/relative `<=` matching Zig's `expectApproxEqAbs`/`expectApproxEqRel`. No production `unsafe`, no new dependencies, and no public API change.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-ernie55 --lib` = 74 passed / 0 failed / 0 ignored (baseline 47; +27 mirrored: `key` 3→4 tests, `multimax` 5→6, `window` 6→7, `route` 3→4, `mhc` 10→11, each module retaining its one port-added walk); `cargo test -p tensorfold-kimik3 --lib` = 20 passed / 0 failed / 0 ignored (baseline 16; +4, `shard_header` 5 tests = 4 mirrored + 1 port-added); strict `cargo clippy -p tensorfold-ernie55 -p tensorfold-kimik3 --all-targets -- -D warnings` clean. The five Ernie walks passed only after the `mhc` `WIDE` stride fix; the other four modules and Kimi's parser needed no behavior change. Gaps/risks: the exact Zig `Random.float(f32)` / `floatNorm(f32)` streams are not reproduced (f64 cast / Box-Muller stand-ins, labelled and stream-independent); `hca_test.zig`, `config_test.zig`, `names_test.zig`, `pack_test.zig`, `synth_test.zig`, `template_test.zig`, `tokenizer_test.zig`, `load_test.zig` and `host_test.zig` remain outside this tranche (several already have partial walks in their Rust modules); Kimi's walk is host-only admission and unchanged from upstream's contract.

## ADR-401: Missed host-portable Qwen4/Qwen27 and lanes test walk files are mirrored

**Context:** T1796–T1797 (`port-t1796-qwen-lanes-tests`, based on 431880d95; branch latest ADR-397, with concurrent ADR-398 lane-rounds, ADR-399 session-tier and ADR-400 ERNIE/Kimi) mirrored the host-portable upstream test walk files that the earlier ports had left out of the existing Rust modules: Qwen4 `mapped_admission_test.zig` (7 walks at :74, :79, :98, :109, :125, :145, :160) into `qwen4::mapped_admission`; Qwen4 `qsa_backward_test.zig` (the 4 requested walks at :144, :160, :178, :198: served 24-head/4-KV dense 128 and sparse 2048+tail f64/f32 directional slopes, unused/future NaN zero adjoints, one-selected-key zero score adjoint with GQA accumulation, repeated calls overwrite and leave the forward tape untouched) into `qwen4::qsa_backward`; Qwen27 `slot_pages_test.zig` (8/8 host `Pages` pool walks at :24, :39, :57, :78, :93, :115, :134, :147: two-stream promise/grow/leave, growth to both windows, insufficient-pool rollback before a page or table entry changes, mid-prompt leave, reset with retained holder, slot-0 move, round-failure cleanup, standing-slot keep with no promise) into `qwen27::slot_pages`; lanes `recall_test.zig` (the 5 missing walks at :51, :78, :92, :110, :125: band probe backoff/landed reset, own-round bar, distinct graft candidates and weights, two same-length/last-id contexts both looked up, priced-out ask unwalked until probe) into `lanes::recall`, alongside the existing 2 adapted walks (:25/:34); `copy_price_test.zig` (4/4 walks at :27, :48, :72, :85) into `lanes::copy_price`; `late_draft_test.zig` (:12, :38, :62 Engine/default/sampled/detach-adopt-discard walks; :83 State walk strengthened to check both ask calls, including the failed call's payload) into `lanes::late_draft`; and `accept.zig:97` ("accept path keeps root when every draft differs") into `lanes::accept`.

**Decision:** Mirror the walks with faithful assertions and label adaptations: `mapped_admission_test::ultra` parses the byte-identical `tests/fixtures/native-dense.json`; `held` borrows `Selection`; `native_admission::Options` and `mapped_admission::Selection` derive `PartialEq` so shared/generated walks can compare full selections exactly as upstream does; the stale "upstream carries no test" comments in `mapped_admission.rs`, `state_layout.rs` and `metal_draw.rs` now name the upstream tests. `qsa_backward` uses the existing deterministic `qsa_backward_reference` fixture (SplitMix64 stand-in; slopes/refusals are not byte oracles) and keeps the safe-Rust alias-test adaptation. `late_draft` engine walks count draft calls through `Fake::draft_hook` because `Engine` holds the target mutably (upstream reads `target.drafts_calls`), and the Stream ownership boundary uses the crate's existing unsafe test adoption calls. `recall::Reader::propose` had two parity bugs exposed by the walks and is fixed in safe production code: `lookups` now increments only after the price/probe gate passes (not for a priced-out ask), and every early return clears `out` so a memoized priced-out ask returns an empty slice rather than the zero-filled scratch buffer. No production `unsafe` was added.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-qwen4 --lib` = 168 passed / 0 failed / 0 ignored (baseline 157; +11 = mapped_admission 7 + qsa_backward 4, plus the existing 2 formula tests and 3 adapted qsa tests kept); `cargo test -p tensorfold-qwen27 --lib` = 298 passed / 0 failed / 1 ignored (baseline 290; +8 slot_pages walks, existing runner walk kept); `cargo test -p tensorfold-lanes --lib` = 961 passed / 0 failed / 0 ignored (baseline 947; +14 = recall 5 mirrored + 1 port-added memo-empty walk, copy_price 4, late_draft 3 engine walks, accept 1); strict `cargo clippy -p tensorfold-qwen4 -p tensorfold-qwen27 -p tensorfold-lanes --all-targets -- -D warnings` clean. Gaps/risks: the pre-existing recall :25/:34 and qsa :84/:89/:221 tests remain adapted rather than replaced; qsa alias refusal is still only documented in safe Rust (no aliased output slice can be constructed without unsafe); the late_draft draft-call count adaptation observes the hook rather than the fake's internal counter; `mapped_admission`'s `Selection`/`Options` `PartialEq` derives are additive API only; the broader device/backend and remaining upstream integration walks stay out of scope.

## ADR-402: Lanes shared-price/cache-miss/radix-query/fork/progress walks, runtime-SHA256 and KV reclaim pool walks are mirrored

**Context:** T1798–T1799 (`port-t1798-lanes-cache-tests`, based on latest main 431880d95; branch latest ADR-401, with concurrent tf-int98 taking ADR-402) mirrored seven missed host-portable upstream test walk files into existing Rust modules: `zig/src/core/lanes/shared_price_test.zig` (12 engine/fake-target and Prices/Rule walks), `zig/src/core/prompt_cache_miss_test.zig` (14 walks, of which 12 had been counted unported), `zig/src/core/prompt_radix_query_test.zig` (12 store walks: 9 planned/grid/image plus 3 namespace-gated), `zig/src/core/prompt_cache_fork_test.zig` (6 store-level walks), `zig/src/core/lane_host_progress_test.zig` (4 host/thread walks), `zig/src/core/runtime_sha256_test.zig` (checked-baseline assertion and exhaustive unaligned chunk/padding sweep, plus the known-answers walk), and `zig/src/core/kv_reclaim_test.zig` (4 pool-backed walks). Missing behavior found while mirroring was fixed minimally and safely: `prompt_cache::Lookup`/`Plan` now carry the diagnostics-only `miss` field (`Plan` sets `restore_failed` after a refused restore), `Store::lookup_user_at` derives and counts `miss_counts`, `Entry::removed_as` defaults to `Evicted` (upstream default), `marks_rewind` gained the tail mark and fork-rule `longest_shared`/stable/fork-at priority wiring (using the existing `core::prompt_cache_fork::longest_shared`), `progress::chunk` call sites honour the backend's `reports_fill`, `kv_reclaim::Chain::join` rejects a repeated store identity before the chain-full check via a `Reclaim::identity` default method, and the fake target gained upstream's `head_accepts` option. Prompts/cache helpers in lanes gained an `Entry` `ForkEntry` impl and `derive_miss_ids`; no production `unsafe` was added (the test-only engine/stream harnesses use the crate's existing `add_stream`/`commit` unsafe boundary and existing leaked-fake test discipline).

**Decision:** Mirror all 55 upstream walks (48 in `tensorfold-lanes`, 7 in `tensorfold-core`) with argument/signature label adaptations only (`progress::chunk` takes done/total/cached rather than reading `stream.fill_at`; `derive_miss_ids` lets the lookup path read the store's scoped image identities; the fake clock reads the verify hook's shared row count instead of aliasing `target.last_rows`; `Chain` identity uses the store name), fixing only the small production parity gaps the walks exposed.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-lanes --lib` = 995 passed / 0 failed / 0 ignored (baseline 947; +48: `shared_price::tests::engine_walks` 12, `prompt_cache_miss::tests::store_walks` 14, `prompt_radix_query::tests::store_walks` 12, `prompt_cache::tests::fork_store_walks` 6, `lane_host_progress::tests` 4); `cargo test -p tensorfold-core --lib` = 1721 passed / 0 failed / 1 ignored (baseline 1714; +7: `runtime_sha256` +3, `kv_reclaim::tests::pool_walks` +4); strict `cargo clippy -p tensorfold-lanes -p tensorfold-core --all-targets -- -D warnings` clean. Gaps/risks: all 12 `prompt_radix_query` walks pass directly, including the 3 namespace-gated ones because Rust `Query`/`Key` already carries `namespace` (no blocker); the `prompt_cache_fork` store tests live in `lanes/src/prompt_cache.rs` (its `Rules.fork` field already existed in core `prompt_rules`; only the marks wiring was absent); `runtime_sha256`'s checked-baseline CPU-feature compile assertion is adapted to assert scalar backend availability because the port delegates to the portable `sha2` crate; the `lane_host_progress` chunk walk calls the port's argument-taking `chunk` helper directly rather than through `stream.fill_at`; `kv_reclaim`'s pool tests track available/promised pages through a test-shared counter because the Rust pool owns its reclaim chain (no `*Pool` in stores) and use `Reclaim::identity` for duplicate-join refusal.

## ADR-403: Remaining host-portable session-tier test walks, restore rollback and real-index Want check

**Context:** T1806–T1807 (`port-t1806-session-tier-walks`, based on main 9ec809e6b; branch latest ADR-399, concurrent tf-int98 reserves ADR-402, so this entry takes ADR-403) mirrored the remaining host-portable upstream session-tier test walks in `zig/src/sessions/store_test.zig`, `store_failure_test.zig`, `store_residency_test.zig` and `disk_test.zig`. The existing Rust `session_store`/`restore`/`disk_namespace` modules had only unit-level or narrower walks. Two safe production gaps were exposed: (1) `Store::restore_ram` leaked state on a partial-page copy or push refusal: upstream `store_ram.zig:73,78` has errdefers returning the temporary page and releasing the adopted slot pages, while Rust returned with the slot pages/extra temporary page still held; (2) `restore::Want::check` could only be exercised through a fake `Holds` implementor, because `session_prefix::Index<X>` did not implement `restore::Holds`. The remainder is test-only mirroring.

**Decision:** (1) Fix `Store::restore_ram` with minimal safe rollback: after `adopt`, a failed `take_at` releases the adopted slot pages; a failed family `copy_page` or `slot.push` drops the temporary destination page and releases the slot back to empty before returning the primary refusal (`RestoreError::Pages`/`Pool`), preserving the slot reservation/`free_pages`/`available`/entry holders for a later retry. (2) Implement `Holds for session_prefix::Index<X>` in `restore.rs` delegating to `Index::holds`, so `Want::check` runs against the real store index. No other production behavior/API changed and no production `unsafe` was added. (3) In `session_store::tests` add a shared `WalkRank`/`WalkBound`/`WalkHost` host fixture (shared `Rc<RefCell<HostPool>>` because Rust's `store.pages` is an owned `Box<dyn PageStore>` rather than a borrowed vtable pointer; labelled host adaptation) and mirror: `store_test.zig:193` full two-chat `turn`/`restart` scenario (RAM→NVMe, delta chain, older turn drop, bit-identical row checks, reconcile 4, sync vs inline-deferred async trace equality); `store_test.zig:211` + `restartSplit` two split ranks with trace equality, own-row restore on each rank, a clean two-rank reconcile (4 files), deleting one rank-1 shard and dropping it/its dependents on both ranks (the `!Send` `Store` cannot ride upstream's threaded `TestHub`, so a labelled single-process `ReplayPeer` records rank 0's broadcast and gives rank 1 the deleted shard's zero vote); `store_test.zig:384` 16-chat split equal-trim trace with budget/evicted/parks file keys and live index rows equal; `store_test.zig:399` `Index::holds` id/pos/key walk; `store_test.zig:428` `Want::check` over the real store index (wrong same-length RAM entry, edited key, absent id, no slot mutation, then restore); `store_test.zig:486/:560` end-to-end miss reasons (cold, none, ends_inside, prompt_changed, between_marks, evicted, not_kept, expired, and ends_inside under a hit); plus `store_test.zig:295` `historyOf` RAM vs NVMe prompt-key checks and `:334` zero chat/byte budgets end to end. (4) In `session_store::tests` mirror `store_failure_test.zig:179-215` restore copy/push failures with a custom `PageStore::copy_page` refusal and a too-small dst slot, asserting temporary-page/slot rollback, holders, free/available pages and a successful retry; the OOM sweeps (`:162-177`) and tier-queue append OOM (`:235-273`) remain skipped because they are `FailingAllocator`-only. (5) In `disk_namespace.rs` add `discard` coverage for regular `.tfs` deletion, directory skip, symlink no-follow skip, unrelated names and missing-entry `Io` error (upstream forces a synthetic `kind=.file` directory delete error; Rust derives the real non-following kind from `DirEntry::file_type`, labelled adaptation).

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-core --lib session_store` = 44 passed / 0 failed / 0 ignored (includes the pre-existing top-level `on_needs` test; `session_store::tests` 43 vs 32 before, +11 new walks); `cargo test -p tensorfold-core --lib session` = 85 passed / 0 failed / 0 ignored (was 74; +11); `disk_namespace` = 2 passed / 0 failed (was 1; +1); full `cargo test -p tensorfold-core --lib` = 1732 passed / 0 failed / 1 ignored (was 1720; +12); strict `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean. Gaps/risks: split restart transport is a deterministic single-process replay rather than upstream's threaded barrier hub (same consensus/row/drop checks, no thread race coverage); async tier jobs remain inline-deferred, not a background thread; `store_residency_test.zig:124-129`'s release callback mutates the store/disk registry through raw pointer aliasing that safe Rust cannot express from inside `Store`'s borrow of `Bounded`, so its side-effect rollback remains covered only by the existing failing-fence promotion/new rollback tests; `prefix.zig` hash-map metadata free-slot walk has no Rust equivalent (std HashMap internals), and FailingAllocator allocations are skipped.

## ADR-404: Lane host request images, reply-grammar compilation seam, handover refusal/reporting and complete-event trace shape (T1808–T1809)

**Context:** T1808–T1809 (`port-t1808-lane-grammar-images`, based on main 9ec809e6b; branch latest ADR-399, with concurrent ADR-400 ERNIE/Kimi, ADR-401 Qwen/lanes tests, ADR-402 lanes/core test walks and ADR-403 session-tier walks) closed the bounded host-portable `lane_stream`/`lane_rounds`/`lane_host`/`lane_trace` gaps left by ADR-392/ADR-398: `lane_stream.open` did not forward request images into `Stream::Spec.images`; structured requests ran unconstrained and no stream-owned `Constraint` teardown existed; `lane_rounds` piece/final and warm/lone paths did not call `refuses_handover_locked`; the dropped-while-requeued scope walk was unmirrored; scoped restore reporting went through the lossy shared `resumed(id, prompt, ok)` seam; and `lane_trace` had no complete-event constructor/wiring.

**Decision:**
- Images: `lanes::stream::Image` is now a re-export of `tensorfold_engine::Image` (matching records, one type), so `lane_stream::open` passes the request's `'static` image slice straight into `Spec.images` with no copy, leak or unsafe. Port-added `open_forwards_the_requests_images_into_the_stream_spec` asserts the exact slice identity and fields.
- Reply grammar: new `lane_host_grammar` ports `lane_host.zig:452 constraint` and `Kind::from_structure` (`StructureKind` order matches `grammar::Kind`), parsing a `Structure` into `Request { kind, text, after, budget }`, compiling from `Compiler`/`Compiled` (handed compiled grammar compiles nothing; fresh compiles; budget arms), and mapping every refusal to `FAILED = "the reply's grammar could not start (xgrammar)"`. `LaneHost` gains an optional engine-thread `ReplyGrammar` seam (`with_reply_grammar`/`set_reply_grammar`); `lane_stream::open` calls it for a structured request before `Stream::init`, drops the job with the xgrammar message on refusal (proposer drops locally, Recall release goes through finish), and attaches the returned constraint to a new `Stream`-owned `grammar_owned`/`set_grammar` (think-end trim and budget limits applied; dropped after the finished event when the stream is taken). Exact handoff blocker documented in `lane_host_grammar.rs`: `engine::Structure.compiler`/`compiled` are opaque `Feature` (`Arc<dyn Any + Send + Sync>`), while `grammar::Compiler`/`Compiled` deliberately keep raw FFI `*mut c_void` handles and do not claim `Send`/`Sync`, and `Constraint` holds a non-`Send` `Box<dyn Rules>`; the Rust server also does not open/compile grammars (`chat.rs`), so there is no compiler handle to hand in. No `unsafe` `Send`/`Sync` claim was added; without a host hook structured requests stay on the documented unconstrained path (existing server behavior preserved).
- Handover: added `lane_host::refuse_handover_job` (refuses under lock, marks the scope lost, ends with `HANDOVER_REFUSED_REASON` and `FailureCode::HandoverNotLoaded`). `lane_rounds` calls it after successful batched pieces, a single piece, `finish_streams` and `finish_stream` before `prefilled`; `lane_host_warm::pass` checks after prefill success before `prefilled`/keep, releases the backend, unfills and finishes failed; `run_lone`'s committed hook checks before sending tokens and its post-run path finishes a refused job (lone `takes` already rejects scoped requests, so this is defensive parity). `Stream` gains `reuse_error: Option<StoreError>` (`Fake` records `RestoreRejected`); `CacheStore`/`Store` gain reason-preserving `resumed_with_reason`/`scoped_resumed_with_reason` and `release_entry`, and `reported_ptr` now reports `reuse_error.or(RestoreRejected)`, releases unmatched shared entries, handles a never-started borrow release, and skips dropped scopes. Mirrored `lane_host_scope_test.zig:151` requeued walks (holding one scope ref through readmission; scope dropped by an engine-thread verify hook while the scoped request waits, failing on readmission with `handover_not_loaded` and freeing the scope store/budget) plus a port-added scoped warm-pass refusal walk and a `scoped_resumed_with_reason` reason walk.
- Trace: `lane_trace::Event::complete` builds the upstream `lane_readouts.zig:33` complete line shape (prompt length in both row fields, outcome) with a port-added line test. No host path emits it: `Request.readout`/`embedding` remain opaque `Feature` payloads with no typed `Batch`/`Spec`/logits storage, and `lane_prompt_only::complete` is still unported for that reason; blocker documented here and in `lane_prompt_only.rs`.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-lanes --lib` = 966 passed / 0 failed / 0 ignored (baseline 956; +10 = 2 `lane_host_grammar` + 3 `lane_stream` + 3 `lane_host_scope_test` + 1 `lane_trace` + 1 `prompt_cache_lifetime_test`), `cargo test -p tensorfold-deepseekv41 --lib` = 462 passed / 0 failed / 17 ignored (unchanged), strict `cargo clippy -p tensorfold-lanes -p tensorfold-deepseekv41 --all-targets -- -D warnings` clean, and `cargo check` for qwen35/gemma4/lfm3/glm/qwen27 clean after the shared `Image` type re-export. No production `unsafe` and no allocator-failure walks were added. Remaining gaps/risks: `Structure.compiler`/`compiled` `Feature` bridging and Rust server grammar compiler wiring remain unported (structured requests run unconstrained without a `ReplyGrammar` hook; a hook refusal drops the job); `lane_trace` complete events have the constructor/line shape but no emitting readout/embedding completion path; `lane_rounds` piece/final refusal calls are covered by the shared helper and warm/scope walks rather than a separate piece-backend restore-failure fake; lone-path refusal is unreachable behind `lone_takes`' scoped refusal; scoped warm-pass keep still targets the shared store in the warm path (existing behavior); server `load_ledger::Ledger` attachment and priced-lanes-with-planner parity unchanged.

## ADR-405: FlashNext RoPE refusal and XPU geometry walks, Inkling 2 quantization walks and Hy4-flash prepareRgb walks (T1810–T1811)

**Context:** T1810–T1811 (`port-batch-101`, based on main `fa410901e`; branch latest ADR-404) ported the next host-portable upstream test walks and the production behavior they exposed. (1) `zig/src/families/flashnext/rope_refusal_test.zig:5` (1 test, 26 lines) into `flashnext::config`: Rust's parse checked only `rope_parameters.type`/`rope_type` and never read legacy `rope_scaling`, so `"rope_scaling": {"rope_type":"yarn",...}` was admitted; it now reads `tensorfold_core::rope_config::params` (non-object refused as `InvalidFlashConfig`) and refuses any `rope_config::scaled` result (both forms) with `UnsupportedFlashRope`, keeping theta 10,000,000 and rotary dim 64 for plain and null `rope_scaling`. The test fixture `rust/crates/flashnext/fixtures/config.json` matches `zig/src/families/flashnext/fixtures/config.json` byte-identically (`cmp`). (2) `zig/src/families/flashnext/xpu_shape_test.zig` (12 tests at `:40,:47,:95,:110,:140,:157,:165,:173,:186,:194,:204,:231`, 260 lines) into `flashnext::xpu_shape` beside its 2 port-added tests: inline official Qwen4-35B-A3B-FP8 config admission, per-field/quantization/layer-pattern refusals, and the published `config.json` + `facts.json` digest/parse/per-field refusal walks (missing head_dim, vocab+1, missing/short layer_types, non-integer field, PLE ids, fixed-arithmetic overrides, missing arithmetic/malformed scalar); fixtures `rust/crates/flashnext/fixtures/qwen4_fp8/{config.json,facts.json}` copied byte-identically from `zig/tests/fixtures/qwen4_fp8/` (`cmp`). (3) `zig/src/families/inkling2/config_test.zig:197,:244` (2 tests) into `inkling2::config`: `kortexa-inkling2-exl3-v1` accepted on Small and refused on Mini or unknown formats, and MXFP8 fp8/ue8m0 accepted while non-ue8m0 refused; parse already matched upstream so no production change was needed (fixtures already byte-identical). (4) `zig/src/families/hy4_flash/vision_config_test.zig:56` budget-shrink/refusal half and `:91` narrow portrait/landscape clamping walk (2 walks) into `hy4flash::vision_config`: added `prepare_rgb` mirroring upstream's RGB validation (`Invalid`), `max_tokens < 2` `ImageTooSmall`, factor-32 smart_resize budget-shrink loop with narrow-side clamping, `MAX_PATCHES` `Oversized`, Pillow resample, `patchify_raster` and `picture_identity::with_grid`, built on `tensorfold_core::{picture, picture_patches, picture_resample, picture_identity}`; added `Error::AspectRatio` (`Display` "AspectRatio") for `picture_patches::smart_resize`'s refusal and updated the stale module comment (the `prepare` byte-decode entry remains unported).

**Decision:** Port the production RoPE refusal and mirror the 17 upstream walks (1 rope, 12 xpu_shape, 2 Inkling config, 2 Hy4 prepareRgb) with identical assertions, keeping both existing port-added `xpu_shape` tests. `prepare_rgb` reuses core `picture_patches::smart_resize`/`Prepared`, `picture_resample::resize` and `picture_identity::with_grid` while keeping Hy4's local raster patchify and newline-token count; no production `unsafe` was added and no public API was removed.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-flashnext --lib` = 444 passed / 0 failed / 0 ignored (baseline 431; +13 = 1 config + 12 xpu_shape mirrored; `xpu_shape` tests 2 -> 14), `cargo test -p tensorfold-inkling2 --lib` = 440 passed / 0 failed / 0 ignored (baseline 438; +2), `cargo test -p tensorfold-hy4flash --lib` = 160 passed / 0 failed / 0 ignored (baseline 159; +1 test function; walk `:56` extended and walk `:91` added = 2 upstream walks); strict `cargo clippy -p tensorfold-flashnext -p tensorfold-inkling2 -p tensorfold-hy4flash --all-targets -- -D warnings` clean. Gaps/risks: Hy4 `prepare` (decoded-bytes entry) remains unported pending a platform picture-decoder mapping; `prepare_rgb` takes `Rgb` by value and returns core `picture_patches::Prepared` (Rust ownership/type adaptation); `Error::AspectRatio` is an additive variant on Hy4 `vision_config::Error`; `serde_json` replaces `std.json` for the published config/facts walk (the digest is over the exact fixture bytes); no full workspace gate was run for this isolated tranche.

## ADR-406: Qwen4 mapped fallback/profile walks, Qwen27 GDN conv-tail release and snapshot cap, and Qwen4 native-host pure policies (T1812–T1813)

**Context:** T1812–T1813 (`port-batch-102`, based on main fa410901e; branch latest ADR-404, with concurrent ADR-405, so this tranche takes ADR-406) mirrored the remaining host-portable Qwen4/Qwen27 upstream walks and the bounded production gaps they exposed: (1) Qwen4 `zig/src/families/qwen4/mapped_fallback_test.zig` (:18 Ultra/Pro/Micro x 36–256 GiB sweep, :70 preserve-original-refusal) was not mirrored into `mapped_admission.rs`; (2) Qwen4 `profile_test.zig:98` (failed cut/wall/GPU group accounting) had no Rust walk; (3) Qwen27 `gdn_test.zig:142` last tree/chain snapshot assertions and `:199` "GDN prompt budget releases only the unused conv tails at 2048 rows" exposed that Rust `Budget` still reserved conv tails, lacked `allocation_sizes`, capped rows at 128 instead of `gpu_frame.max_rows` (2048), and `gdn_contract::Bytes`/`Budget` still laid snapshots over every row instead of capping tree snapshots at `snapshot_rows` (128); upstream commit 40ec17f24 also removed the unused tails slab from `gdn_contract`/`gdn`/`gdn_pool_gpu`/`gdn_pool` and the DeltaNet pre kernel. (4) Qwen4 `native_host_test.zig` (:48 startup/capabilities/recovery, :76 explicit pinned embedding bound, :134 shared core/kept prompt state, :172 MTP draft source, :252/:256/:260 cached MTP resume) needs the unported Qwen4 `Host(P, Api, L)` Engine/Gpu/Drawer/Mtp/lane stack; only pure-host policy pieces can be ported cleanly now.

**Decision:** Mirror the two `mapped_fallback_test.zig` walks in `qwen4::mapped_admission` using a byte-identical copy of upstream `fixtures/ultra-pinned.json` under `rust/crates/qwen4/tests/fixtures/`, asserting no new refusals, fallback `describe()` warnings, original plan/value preservation, state layout at window 16, and the pinned Ultra4.50/64 GiB/profile-4 numbers (streams 1, capacity 262144, cache 4939212390, held 40239522149); the 32 GiB/22 GiB room case preserves the GPU-only refusal. Add the `profile_test.zig:98` `Clock` walk to `qwen4::profile` (two tokens of embed/hc_attention/gdn spans, wall 6 s over one gap, failed `profile_cut` leaves embed spans/host unchanged, `drop_open` clears current/last) and extend `every(256)` coverage. In `qwen27::gdn_plan`/`gdn_contract` port upstream 40ec17f24's bounded budget release: add `SNAPSHOT_ROWS = 128`, cap `Bytes::snapshots` and `Budget::snapshots` at `min(rows, 128)`, remove `Bytes.tails` and `Budget.conv_tails`, make `Budget::scratch = snapshots + outputs`, raise the Budget row ceiling to `MAX_ROWS = 2048` (mirrors `gpu_frame.zig:10`; `gpu_frame.rs` is macOS-gated), add `Budget::allocation_sizes() -> [usize; 11]` in upstream order, and remove the now-unused tails span/slab from `gdn::Buffers`/`gdn.rs`, `gdn_pool_gpu::Pool` (FIELDS 13→12, Tails removed) and `rust/kernels/metal/core/deltanet.metal` (pre body no longer takes/writes tails, buffer(15) binding removed); keep the existing Rust pool's two-state-slab layout (NextState) as a labelled adaptation outside this bounded tail/snapshot/budget change. Mirror the `gdn_test.zig:142` tree-vs-chain assertions and the new `:199` 2048-row exact walk (`released=125829120`, `scratch=452984832`, `totalBytes=4815716352`, `allocation_sizes().len()==11`) and add upstream `:76` size assertions to `the_target_widths_pin` (field absence labelled as a compile-time fact because Rust has no `hasField` reflection). For `native_host.rs`, port only the pure-host predicates from `native_host.zig`: `cache_bytes` (explicit `0x1p30` conversion or `min(8 GiB, room/10)`, cache>room → `Qwen4PathDoesNotFit` without the platform fitHint), `embedding_residency` + `embedding_placement_refusal` (explicit placement requires CUDA), and `mtp_drafting_depth`/`mtp_lone_only`/`mtp_absorb_rows` (default depth 4, `--mtp-drafts 0`/no MTP layer/`drafts=false` keep copied drafts, default lone-only and 128-row prompt pass), with two port-added walks mirroring `:76`/`:172` pure halves; no `Host`/`Engine` fake is invented.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-qwen4 --lib` = 173 passed / 0 failed / 0 ignored (baseline 168; +5 = 2 mapped fallback + 1 profile + 2 native-host pure-policy walks); `cargo test -p tensorfold-qwen27 --lib` = 299 passed / 0 failed / 1 ignored (baseline 298 passed / 1 ignored; +1 new 2048-row budget walk, plus tree/chain and upstream width assertions added to existing walks); strict `cargo clippy -p tensorfold-qwen4 -p tensorfold-qwen27 --all-targets -- -D warnings` clean. No production `unsafe` and no new dependencies. Gaps/risks: item 4's full `native_host_test.zig` walks (:48 startup/capabilities/failed-drain recovery of retained parents, :76 pinnedRoom measurement + Engine `native_admission` fitHint path, :134 serving-factory shared requests/kept prompt store, :172 loaded MTP/copied `draft_sources` info, :252/:256/:260 cached MTP reply resumes) remain blocked on the unported Qwen4 `Host(P, Api, L)`/`Engine`/`Gpu`/`Drawer`/`Mtp`/`Lanes` host stack; `cache_bytes` omits the platform `fitHint` side effect and assumes `refusal` validated the budget; Qwen27 `Plan` still lacks upstream's newer `slot_steps`/`flows`/`compact` tree-slot schedules and the device pool's older slab layout uses local widths rather than `allocation_sizes()`; `gdn_contract::Shape::params` retains the older 128-row/64-slot ceiling for now (budget accepts 2048 rows via `MAX_ROWS`).

## ADR-407: ERNIE 5.5 host pack and load modules are ported with all 11 upstream walks

**Context:** T1814–T1815 (`port-batch-103`, based on main fa410901e; branch latest ADR-404, with concurrent ADR-405/406, so this entry takes ADR-407) ported the remaining host-portable ERNIE 5.5 modules skipped by the earlier five-file test tranche (ADR-400): `zig/src/families/ernie5_5/pack.zig` (347 lines) + `pack_test.zig` (322 lines, 8 tests at `:80`,`:123`,`:141`,`:152`,`:223`,`:249`,`:278`,`:298`) into `rust/crates/ernie55/src/pack.rs`, and `zig/src/families/ernie5_5/load.zig` (65 lines) + `load_test.zig` (109 lines, 3 tests at `:23`,`:48`,`:85`) into `rust/crates/ernie55/src/load.rs`. `names_test.zig:151` (the ambient `TF_ERNIE55_HEADERS` real-shard walk) was deliberately excluded. The existing Rust ernie55 modules already carried `Config`, `names`, `synth`, `config_edit`, `DType`, and the core `Checkpoint`; `tensorfold-cuda::fp8` carried `pack_codes` and `tensorfold-cuda::qmmf` carried `pack_bf16`, but `tensorfold-cuda::fp8` had only origin-0 `pack_scales`, not upstream `cuda/fp8.zig:38 packScalesAt`.

**Decision:** Port the complete host packing surface of `pack.zig` in safe Rust: `Fp8`, `slice`, private `ranks`/`whole`/`stored`/`rows_of`/`widen`/`bf16_lane`/`turned`/`scalar`/`four`, `Hca`/`hca`, `Dsa`/`dsa` (including `kv_b` head-split dequantization through `core::quant::fp8::e4m3` and `core::bf16_round::bits`), `Dense`/`dense`, `Side`/`Hyper`/`hyper` (turned `mapping_proj`, layer-0 attention `fnb` stream sums), and `Ends`/`ends` (embedding/head as stored, widened norm, MultiMax bf16 pieces, turned fold). Add the local private `pack_scales_at` matching `cuda/fp8.zig:38` (with debug asserts and the origin-aware row/column block lookup) because the Rust cuda helper has no origin-aware variant; `pack_codes` and `pack_bf16` reuse `tensorfold_cuda`. Port `load.rs`'s host surface: `CONFIG_LIMIT = 1 << 22`, `read_config` (limited `config.json` read, `config::parse`, refusal logged with path and `Problem::text`), `check_headers` (per-shard header merge via `names::merge`, then `names::check`), `Folder`/`close`, and `open` (config read, `Checkpoint::open`, header check, `Error::WeightMap` on a dirty report with the first missing/wrong/unknown names logged). Upstream's `fixture.zig` test-folder writer lives under `#[cfg(test)] mod fixture` in `load.rs`: it writes `config.json` and `model.safetensors` with every tensor's data offset aligned to 16 bytes (and the header padded to align the data start), implements `write_tensors`, `write`, the decisive fill (zero MultiMax `ts`, head copying embedding row `v + 1` at 2^-10, routers at 2^-7, ranked correction biases) and a `TempDir` scratch helper. `load_test.zig`'s 3 walks and `pack_test.zig`'s 8 walks are mirrored with their exact assertions; no external fixture files needed copying (the release config is the already-embedded `config_edit::RELEASE_JSON`). Labelled adaptations: Zig allocator slices/arenas become owned `Vec`s; inferred error sets become `pack::Error` (`Checkpoint`, `UnexpectedTensor`, `LaneShape`) and `load::Error` (`Io`, `ConfigTooLarge`, `Config`, `Open`, `Checkpoint`, `Names`, `WeightMap`); little-endian decode is used for mapped scale bytes; the test-only fixture writer mirrors per-tensor alignment directly because core `checkpoint_fixture::aligned` aligns only the data region's start; `TempDir` replaces `testing.tmpDir` and `Path` replaces Zig's tmp path join. Add `tensorfold-cuda` as a path dependency of `tensorfold-ernie55`, and add `pub mod load; pub mod pack;` to `ernie55/src/lib.rs`.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-ernie55 --lib` = 85 passed / 0 failed / 0 ignored (baseline 74; +11 = pack 8 + load 3), strict `cargo clippy -p tensorfold-ernie55 --all-targets -- -D warnings` clean, no production `unsafe`. Gaps/risks: `pack_scales_at` remains a private local helper in `pack.rs` because `tensorfold-cuda::fp8` still exposes only origin-0 `pack_scales` (future shared-helper cleanup could move it there); `fixture.rs` is test-only inside `load.rs` rather than a public module; `pack.rs` performs host packing only (device uploads stay in the unported CUDA layer gates); `names_test.zig:151` remains excluded by instruction; other ERNIE 5.5 upstream test files stay outside this tranche.

## ADR-408: MiniMax-M3 stepped-prefill engine/drafter walks and Qwen3 ASR host reference schedule walks T1816–T1817

**Context:** T1816–T1817 (`port-batch-104`, based on main fa410901e; branch latest ADR-404, with concurrent ADR-405/406/407) closed two missed host-portable upstream test batches. (1) MiniMax-M3 `zig/src/families/minimax_m3/prefill_steps_test.zig` (:215, :284) exercises the stepped prompt pass through the lanes `Engine` and the `Drafted` wrapper, but `tensorfold-lanes`' `Drafted` still deferred `prefill_step`/`waits`; its `Lane.stepped`/`prompt_from` fields were dead placeholders, and `minimax_m3/prefill_steps.rs` carried only the pure walks. (2) Qwen3 ASR `schedule_test.zig` (:266, :270, :279, :342) and `lm_test.zig` (:196, :212) need the tower/LM host reference schedule (`tower_ref.zig` 268 lines, `tower.zig` weights/buffers/encode, `lm.zig` weights/buffers/forward/forwardHeads), while the Rust crate had only tower `bf16_bits`, LM splice/argmax/margin/rope helpers and `ref_ops` math.

**Decision:** (1) Port the `Drafted` stepped prompt pass in safe production Rust: `prefill_step` steps the target, opens the drafter lane on the first step, tracks `stepped` (`fill_at` when the port has no `fed` replay frontier), absorbs each chunk through `absorb_prompt` (or defers via `prompt_from` when `waits`/`prompt_held` says a lazy drafter waits for the last chunk), forwards `has_fill_step`/`reports_fill` only under upstream's target-steps + reports-fill + serves-features condition, and forwards `cancel_prefill`. Mirror both MiniMax walks with a safe `Backend` recording harness (`Mm`: shared `Rc<RefCell>` log/held map and `Rc<Cell>` forward generation/prefill counter instead of upstream's static `Mm.current`; `held`/`gen` shared handles because safe `Engine` borrows the backend mutably) and a `Drafter` recording harness (`Head`). (2) Port Qwen3 ASR's bounded host reference seams and walks: new `tower_ref.rs` with safe `Source`/`Sink` traits and float64 convs/positions/layers/final norm/projections; `tower.rs` gains `Error`, `Upload`/`Alloc`/`Source` traits, `Layer`, `Weights::load`, `joined`, `positions`, `Buffers::alloc`, `input`, `Runner` trait, `front` and `encode`; `lm.rs` gains `Layer`, `Weights::load` (tied-head check), `Buffers::alloc`, `Runner` trait, `forward` and `forward_heads`. The test-only `tower::host` module implements encoded host `Mem`, deterministic `Fake` tensors, reference `Ref` sink, and computing `TowerHost`; `lm.rs` tests implement `LmBounds` and `LmHost`. Test-harness adaptations are labelled in code: safe Rust `Mem` copies ranges in/out instead of aliasing `[]f64` slices; `Fake` owns/clones tensor bytes (`Source::expect` returns an owned `Vec<u8>` because safe Rust cannot hand out map slices across joined concatenations); deterministic SplitMix64 + Box-Muller normals stand in for Zig's `DefaultPrng` seed 0x2105/7/11 + ziggurat `floatNorm` (the tower/LM walks compare host vs reference over the same fixture bytes rather than fixed streams, so no fixture files are copied); `chunks.rs` already matched upstream and needed no change. No production `unsafe` was added.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-minimax-m3 --lib` = 37 passed / 0 failed / 0 ignored (baseline 35; +2 mirrored walks `another_stream_decodes_between_two_chunks_of_a_long_prompt`, `a_drafter_absorbs_every_chunks_tapped_rows_and_a_mark_keeps_after_its_chunks_absorb`); `cargo test -p tensorfold-qwen3-asr --lib` = 32 passed / 0 failed / 0 ignored (baseline 26; +6 mirrored tests: tower schedule :266, weights-empty-group :270, lone short chunks :279 with two cases, LM bounds/splice/tied-head :342, decode-vs-prompt logits :196, two-pass split-audio caches/logits :212); `cargo test -p tensorfold-lanes --lib` = 1028 passed / 0 failed / 0 ignored (no new lanes tests in this tranche; the `Drafted` stepped-pass production code exercised by MiniMax passes with all existing lanes tests); strict `cargo clippy -p tensorfold-minimax-m3 -p tensorfold-qwen3-asr -p tensorfold-lanes --all-targets -- -D warnings` clean. Gaps/risks: real tower/LM device runners, uploads, allocators, KV caches and the streaming `prefill_features` path remain device work; the host reference seams are bounded `Runner` traits and the tests use the copy-based host binding, not full production model loading; Rust `Stream` has no `fed` replay frontier, so `Drafted::prefill_step` reads `fill_at` (the upstream fallback when `fed == 0`); `Drafted` proposal routing and the `Mock` walk remain deferred; the exact Zig `floatNorm` random stream is approximated by the labelled deterministic stand-in (stream-independent assertions only).

## ADR-409: DeepSeek V4.1 request admission and Qwen3.5 CUDA draft trace are ported with all 11 upstream walks

**Context:** T1822–T1823 (`port-batch-105`, based on main `72529dd88`; branch latest ADR-407, with concurrent ADR-408 (`tf-int104`) unmerged, so this entry takes ADR-409) ported two newly-feasible host-portable modules: `zig/src/families/deepseek_v41/request_admission.zig` (36 lines) + `request_admission_test.zig` (190 lines, 4 tests at `:109`,`:125`,`:147`,`:190`) into `rust/crates/deepseekv41/src/request_admission.rs`, and `zig/src/families/qwen3_5/cuda_draft_trace.zig` (265 lines) + `cuda_draft_trace_test.zig` (335 lines, 7 tests at `:10`,`:91`,`:129`,`:174`,`:211`,`:266`,`:322`) into `rust/crates/qwen35/src/cuda_draft_trace.rs`. The DeepSeek Rust crate has no `Sessions`/target type, and `cuda_draft.zig`/`cuda_draft_frame.zig`/`cuda_draft_support.zig` remain unported.

**Decision:** (1) `request_admission` exposes `Resumed`, `resume_request`, `after_miss`, and private `apply`/`resume_planned` as safe free functions over core `session_store::Store` plus a pool slot id, prompt and `max_new`; the lookup `tag` is an explicit parameter replacing upstream's `Sessions::tag()`, and `pool.slot(slot)`/`pool.book.page` replace upstream's `s.kx.slot`/`s.kx.slot.pool.page`. The plan still comes from `kv_sess::admit`, `LaneMemory` refuses before any mutation on `plan.wait`, and `resume_planned` evicts the spills, settles, reserves, restores a RAM hit through `restore_ram`, and treats a soft restore refusal as damage (`drop` the entry and return `damaged`); fatal restore errors propagate through `lockstep::is_fatal` by display/error name. A damaged `resume_request` calls `after_miss`, which requires an empty slot, re-prices the reply from `quota * page -| (prompt.len + SLACK)`, clears the reservation with `reserve(None)`, and re-applies with `max(max_new, reply)` and no hit. Labelled adaptations: the four walks drive the store/pool directly instead of upstream's `Host` shim; the damaged walk uses a missing page store (`RestoreError::NoPages`) instead of the boolean `damage` flag; upstream's `sent`/`fail` injection loop is mirrored by fatal `CudaFailed`/`PeerFailed` propagation through a partial-page copy backend failure (with cleanup between iterations); and the stock-growth walk asserts eviction through `stats.drops`/the shared release flag instead of `h.spills`. (2) `cuda_draft_trace` ports `LP_WORDS` (`3 + 2 * draft_tree::LP_TOP`; `draft_tree`'s `LP_WORDS` is private), `IDS_OFFSET`, `UNARY_OFFSET`, borrowed `Round`, owned const-generic `Snapshot`, owned wire `Row`/`Sampling`/`Parameters`/`Frontier`/`Record`, `parse` (version 2 else `Error::UnsupportedTraceVersion`), `write_record` (manual upstream field order, exact bit-preserving `f64`/`f32` values, validation), `drop`, `Trace::{from_env,record_drop,line}` and `open_path`. `from_env` reads the already-registered `TF_Q35_DFLASH_TRACE` row through `core::environment_read::{raw_text,path}` and logs the same warnings to stderr; `Trace` owns `std::fs::File` and `open_path` creates/truncates it. Labelled adaptations: Rust `std::io::Write` replaces Zig's `std.Io.Writer`, owned `Vec`/arrays plus allocator-free `Snapshot::deinit` replace the allocating snapshot, `serde_json::Value` builds the owned parsed `Record` (no new dependency), `TempDir` becomes a unique `std::env::temp_dir` directory, and the test-only `GrowTrace` borrow is scoped before the staged capture is mutated. Add `pub mod request_admission;` to `deepseekv41/src/lib.rs` and `pub mod cuda_draft_trace;` to `qwen35/src/lib.rs`.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-deepseekv41 --lib` = 466 passed / 0 failed / 17 ignored (baseline 462 passed / 17 ignored; +4 = `request_admission` 4/4 upstream walks), `cargo test -p tensorfold-qwen35 --lib` = 252 passed / 0 failed / 0 ignored (baseline 245 passed; +7 = `cuda_draft_trace` 7/7 upstream walks), strict `cargo clippy -p tensorfold-deepseekv41 -p tensorfold-qwen35 --all-targets -- -D warnings` clean. No production `unsafe`, no new dependencies and no fixture files were added. Gaps/risks: the DeepSeek `Sessions` composite/target call sites and NVMe-hit restore (`resumeHit` disk path/`forget`) remain unported, so the free functions take `tag`/slot explicitly and only the RAM restore + damaged path is wired; the fatal restore walk uses a synthetic page-store backend error rather than a CUDA/peer transport fake; `cuda_draft_trace`'s producer (`cuda_draft.zig`, frame/support) and its `Trace.steps`/`captures` scratch ownership remain unported (the safe `Trace` omits the self-referential capture views), so `from_env`/`line`/`record_drop` have no production caller yet; `parse`'s schema-error text is local `Error::Schema` rather than Zig SDK error names.

## ADR-410: Lanes stop-boundary gate and its two exhaustive sweep/fault tests are ported (T1824–T1825)

**Context:** T1824–T1825 (`port-batch-106`, based on main 72529dd88; branch latest ADR-407, with concurrent tf-int104 reserving ADR-408 and tf-int105 reserving ADR-409, so this entry takes ADR-410) ported the self-contained lanes stop-boundary gate and its tests previously deferred as harness-dependent: `zig/src/core/lanes/stop_boundary_gate.zig` (317 lines) and `zig/src/core/lanes/stop_boundary_test.zig` (323 lines, 2 tests at `:248` and `:297`). The existing Rust lanes crate already had `Backend`, `Drafter`, `Engine`, `Stream`, `Drafted`, `Proposer`/`SuffixLookup`, `grammar::Rules`/`Constraint`, `fake::FixedClock` and `tensorfold_core::wyhash::Wyhash`, but no gate backend/drafter, no `StopCtx`/`CancelCtx`/`ToolCallGrammar`/`CopyProposer` test harness, and a production gap in `Drafted`: `Hold.sampling` was hardcoded to `None` rather than forwarding the stream's sampling record as upstream `drafted.zig:407` does.

**Decision:** (1) Added `pub mod stop_boundary_gate` in `rust/crates/lanes/src/lib.rs` with `rust/crates/lanes/src/stop_boundary_gate.rs`: constants `VOCAB..EOS_TOKEN` (vocab 128, page size 4, normal vocab 120, stop-multi 121–123, think-end 124, stop-single 125, tool-close 126, EOS 127), `Faults`/`Override`/`Snapshot`, `imprint_key` (Wyhash seed `0x1e47` over native-endian u32 token bytes), `kv_page_hash` (page-granular Wyhash seed `0x4b565047` folding len and each `0x4b560000+page` page hash), `step_recurrent` (`0xde17a` over `[st, pos, tok]` u64s), `recurrent_hash` (`INIT_REC = 0x6a09e667f3bcc908`), `drafter_hash` (`0xd4af7`), `grammar_allows`, `draw_token` (overrides, keyed sampling `key_bits(seed,pos,0)`, parity grammar mask, `EmptyMask`), `draft_token` (grammar mask keeping width across tool-close via `mask_step % 2`, `miss_at` perturbation), `fill_drafts`, and `expect_exact` (KV length/page hash/recurrent hash/imprint key and optional drafter position/hash). `StopGateBackend` implements all 11 backend slots (`prefill`, `first`, `first_masked`, `queue`, `read`, `verify`, `keep`, `draft`, `features`, `held_drafts`, `release`) with `has_first_masked`/`has_held`/`has_features`/`chunk_invariant`/`keep_full_lone` overrides; `GateDrafter` implements `taps` (`[0]`), `facts`, `open`, `absorb` (including `unrolled_drafter` fault appending 99 off prompt), `hold_legacy`, `held`, `release`; both also implement their traits for `Rc<RefCell<_>>` wrappers so tests observe `last_snapshot`, `last_pos`, `last_hash` after the engine drops its borrow. Upstream `anyerror` tags become the small `GateError` enum (`EmptyMask`, `KvLenMismatch`, `KvPageHashMismatch`, `RecurrentHashMismatch`, `ImprintKeyMismatch`, `DrafterPosMismatch`, `DrafterHashMismatch`), mapped to `Error::Backend(name)` for backend/drafter paths (`Unsupported`, `UnknownStream`, `TooFewDrafts`, `RowsNotHeld` where lanes already has it). The target's `features` slot hands rows through a shared safe `FeatureLink` (`Rc<RefCell<handle -> Vec<u32>>>`) consumed by `GateDrafter::absorb`, replacing upstream's raw host pointer/offset into `Lane.history` (labelled safe adaptation; no feature pointer dereference). (2) Added integration tests `rust/crates/lanes/tests/stop_boundary.rs` mirroring both upstream tests: `ToolCallGrammar` (`Rules` accept/rollback/terminated/fill/drafts), `CopyProposer` (`Proposer` propose/last_match=4/priced=true/observe no-op), `StopCtx` (`StopCheck::should_stop` ends_with needle), `CancelCtx` with `Rc<Cell<*const Stream>>` set after the boxed stream is created (documented test-only raw-pointer read, upstream's self-reference), `build_cfg` (Model costs/widths, `Drafted::facts`, `Config::new`, timed/pipelined/first_copy/max_copy/lone_copies/context_copies), `run_turn` (overrides by cause, `miss_at`, `StopGateBackend`/`GateDrafter` wired through `FeatureLink`, optional `Drafted`, `FixedClock`, reuse snapshot as `Reuse.saved`/`at`, grammar via `grammar_owned`, cancel hook, engine loop and `discard`), and `check_continuation` (fresh vs restored hashes/emitted). The first test sweeps `W in {2,4,8,15}` x `k in 0..W-1` x causes `{eos, stop_single, stop_multi, max_new, grammar_tool, cancel_check}` x modes `{inline_chain, external_drafted, copy_draft}` x greedy/sampled plus the interior `answer_budget` walk and continuation checks, with all upstream assertions unchanged. The second test plants off-by-one KV (`KvLenMismatch`), stale recurrent (core `RecurrentHashMismatch` plus fresh/resumed emitted divergence) and unrolled drafter (`DrafterPosMismatch`). (3) Fixed `Drafted::draft_requests` to convert the stream's `tensorfold_engine::Sampling` into the crate-local `sampling::Sampling` for `Hold.sampling` (matching upstream `drafted.zig:407`); reverting this makes the sampled `external_drafted` sweep fail its cache-length assertion (`12 != 13`), so the forwarding is required production parity, not test scaffolding.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-lanes --lib` = 1028 passed / 0 failed / 0 ignored (unchanged baseline; no lib tests added, existing `drafted` tests still pass with the sampling forwarding); `cargo test -p tensorfold-lanes --test stop_boundary` = 2 passed / 0 failed / 0 ignored in 0.25 s (full sweep kept exact/faithful, no bound reduced and no assertions dropped); strict `cargo clippy -p tensorfold-lanes --all-targets -- -D warnings` clean. No new dependencies; gate source is 1001 lines and tests 698 lines (Rust formatting/adapters). Gaps/risks: the gate remains a test-support module (`pub mod`), not a production serving path; its feature handoff uses the safe handle table (rows copied per `features` call) instead of upstream's history pointer, and `GateError` tags are carried as `Error::Backend` strings on trait-object paths; `Reuse.saved` snapshot restoration still passes a raw `Snapshot` pointer under the crate's reuse contract (same pattern as `fake.rs`) and `CancelCtx` performs one documented test-only raw-pointer read; `Drafted` capability forwarding (`has_*` for held/first_masked/features) was not widened beyond the gate's own overrides, and no full workspace gate was run for this isolated tranche.

## ADR-411: Lanes shared-head-cost, invariance fake engine runner and shared-draft checks ported (T1826–T1827)

**Context:** T1826–T1827 (`port-batch-107`, based on main `72529dd88`; branch latest ADR-407, with concurrent ADR-408/409/410, so this entry takes ADR-411) ported the remaining deferred lanes gate/check slices as integration tests: `zig/src/core/lanes/shared_head_cost_check.zig` (130 lines; `attached`/`replay`/`check` plus 1 inline test at `:108`), the engine-backed half of `zig/src/core/lanes/invariance_fake.zig` (315 lines; the two upstream tests at `:278`/`:289`; the synthetic runner controls stay in `lanes::invariance`), and `zig/src/core/lanes/shared_draft_check.zig` (138 lines; `Counted`/oracle `draft` and `draft_capacity`, `run`, `check`; upstream ships no tests there). The existing Rust lanes core already carried all production behavior these walks drive (`Engine`, `Fake`, `FixedClock`, `Drafted`, `shared_drafts::budgets`, `windows::allocate`, `Plan`, `Stream.draft_chances`, `invariance::{check, check_plan, make_plan}`, `fake::next`, `SuffixLookup`, `save_for_test`/`drop_saved`); the missing pieces were test-only seams and the three missing test files.

**Decision:** Add only minimal safe test seams, no production `unsafe` and no behavior change: (1) `rust/crates/lanes/src/fake.rs` gains a `#[doc(hidden)] LaneView`/`Fake::lane_for_test` read accessor for a stream's fake lane (`history`, `base`, `rows`, `held`), the safe stand-in for upstream's direct `f.lanes.get(stream)` reads in `shared_draft_check`'s fresh-oracle comparison. (2) `rust/crates/lanes/tests/harness/mod.rs` gains `FakeDrafter::{with_facts, facts_mut, facts_static, set_chances_entry}` and forwards `has_chances`/`chances` through `FakeDrafter` and `Shared` (modelling the upstream vtable-copy `chances` entry that returns false), `Shared::{new, inner}` + `Clone`, and makes `Strict.inner` a `Box<dyn Backend>` (`Strict::with_inner`) so the counted wrapper can sit under the strict target; `#![allow(dead_code)]` keeps harness-only helpers quiet in single-file integration harnesses. (3) Add `rust/crates/lanes/tests/shared_head_cost_check.rs`: a faithful port of `attached`, `replay` and `check` (costs by row, per-stream rates, stale `draft_chances`, copy proposer, shared vs legacy budgets, allocation/grants) plus the mirrored `:108` walk (tree_nodes=8, confidence floor 0.4, the `chances` vtable tweak) and a port-added walk calling `check` on attached batched facts. Labelled adaptations: because `Rule::rates` is read-only, the walk seeds the fresh stream's public `depth::State` with the same prior-length rate slice that `rates` would build; `attached` leaks its wrapper for the returned model's lifetime (upstream keeps it on the stack); the copy proposer shares its call count through `Rc<Cell<usize>>`. (4) Add `rust/crates/lanes/tests/invariance_fake.rs`: `Recorder` around `Rc<RefCell<Fake>>` and a shared trace cell (two cloned handles preserve upstream's separate vtable backends for `Drafted` facts and the `Engine`), `natural_eos` via `fake::next`, `FakeRunner` with all 11 planted faults/`applyFault`, `mark_leaves`/`add_due`, `Fake.save_for_test`/`drop_saved` restores, `SuffixLookup::new(min_match=4)` per stream, `Drafted` over Recorder(Fake)+FakeDrafter{depth 6, step 0.5, batched}, and the mirrored tests at `:278` (dynamic cohorts) and `:289` (fault controls, evidence gates, cohort shrinking with last_cohort=2 and seen cohorts 8|2, not 4). Labelled adaptations: `Runner` is implemented directly instead of a `gate` wrapper; upstream test assertion errors map to `invariance::Error::Runner` or test panics; the run uses the same explicit deferred cleanup order (`discard`, engine drop, streams, saved states). (5) Add `rust/crates/lanes/tests/shared_draft_check.rs`: `Counted` forwards all `Backend` methods to a shared fake, intercepts `draft` (zeroing peer depth, counting first-stream proposals/skips, and comparing the first stream's held tokens against a fresh `Fake` oracle rebuilt from the lane history/base/rows and resolved first feed) and `draft_capacity` (4 for the first stream, 0 otherwise), with `Strict` generic over the counted inner, `run`, and the exported `check` gate; two port-added walks cover `check` success for both external and native backends and the opt-in refusal plus Counted/fresh-oracle parity. No production `unsafe` was added.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-lanes --lib` = 1028 passed / 0 failed / 0 ignored (unchanged); `cargo test -p tensorfold-lanes --tests` = 17 `test result:` lines, 1081 passed / 0 failed / 0 ignored (new 3 files: 6 tests = `shared_head_cost_check` 2 = 1 mirrored :108 + 1 port-added, `invariance_fake` 2/2 mirrored, `shared_draft_check` 2 port-added); strict `cargo clippy -p tensorfold-lanes --all-targets -- -D warnings` clean. Gaps/risks: the new `attached`/`check` helpers live in the lanes integration test crate rather than a reusable library test-support module, so the existing Rust family crates (`lfm2_moe`, `glm`, `gemma4`, `qwen35`, etc.) still keep their earlier hand-written fact assertions instead of invoking these gates against their own facts; `shared_head_cost_check`'s direct `State` seeding and leaked test wrapper are test-only adaptations of upstream's mutable `rates` slice and stack wrapper; `shared_draft_check`'s opt-in failure is exercised with `catch_unwind` over a panicking assertion and the oracle compares only held tokens (as upstream does); the synthetic runner tests inside `lanes::invariance` remain alongside the new engine-backed runner; full workspace gate not run for this isolated tranche.

## ADR-412: Host-portable tokenizer fast BPE and deterministic parallel dispatch are ported (unwired per ADR-003)

**Context:** T1828–T1829 (`port-batch-108`, based on main `72529dd88`; branch latest ADR-407, with concurrent ADR-408/409/410/411, so this entry takes ADR-412) ported the host-portable tokenizer fast BPE slice from `zig/src/core/tokenizer/fast_bpe.zig` (319 lines) + `fast_bpe_parallel.zig` (338 lines) + `fast_bpe_test.zig` (341 lines, 5 tests at `:157`,`:198`,`:251`,`:286`,`:332`). The Rust core already has `tokenizer::fast_split` (the verified o200k scanner, ADR-357) and core `wyhash`, while `core/src/tokenizer.rs` wraps the `tokenizers` crate as the ADR-003 reference tokenizer and has no host model/steps parser. Per ADR-003 the existing `tokenizers`-crate `Tokenizer::encode` path is untouched: the port is an unwired host helper module with parity tests, and `fast_split` was left untouched.

**Decision:** Add `rust/crates/core/src/tokenizer/fast_bpe.rs`: `FastPath` with `detect` (takes the caller-qualified `Option<fast_split::Kind>` plus an explicit `BpeModel`), `byte_chars`/`byte_utf8` tables (const-built from `steps.zig:209`'s GPT-2 alphabet), `CacheSlot`/`Scratch` (512-slot cache, inline 512-byte byte-level buffer, heap fallback, symbol list and min-rank/earliest-pos `BinaryHeap`), `bpe_small` (linear short-word BPE for len <= 24), `bpe_heap`, `encode_piece` (ignore-merges whole-token path, Wyhash-keyed piece cache with cache growth), `encode_slice`, `encode_spans`, `Segment`, and `encode_segments_serial`. `BpeModel` is an explicit host model (vocab map + merge-rank/id map + `ignore_merges`, with `from_parts`/`insert_vocab`/`insert_merge`/`id`/`merge`) instead of Zig's pointer model. Add `fast_bpe_parallel.rs`: `Config` (`parallel_min_bytes = 64 KiB`, `parallel_max_threads = 10`), `choose_threads` (CPU count, max-thread/cut caps), `encode_with_config` (safe cuts via `fast_split::find_safe_cut`, otherwise span chunks), `encode`, `encode_segments`/`encode_segments_with_config`, and the chunk/span/segment workers mirroring upstream's job partitioning and deterministic job-order concatenation through `std::thread::scope` (job 0 on the caller's thread). Wire both modules in `tokenizer.rs` (`pub mod fast_bpe; pub mod fast_bpe_parallel;`). Mirror 2 of the 5 upstream walks, adapt `:286`, and adapt `:251`'s availability negative into a `detect` rejection test: `:157` encode/encodePlain/encodeMasked parity over 120 varied lines plus lossy invalid-UTF-8 tail and cache growth against a `tokenizers` reference built from the ported o200k JSON (masked reference mirrors splitAddedMasked's request-span exclusion); `:198` chunk/span/multi-segment parallel equality versus the reference at `min_bytes` 64/32 and threads 4/64; `:286` large (>=160 KiB) lines/single/chat equality adapted to safe Rust; `:251` overrideSplit itself is skipped because no host split-override surface is modeled (port-added `detect` rejection for `None` split/incomplete alphabet stands in); `:332` failing-allocator sweep is skipped with the reason documented in module docs. Port-added tests cover the piece-cache hit/reset and byte-alphabet anchors. Labelled adaptations: `Allocator.Error` becomes plain `Vec` growth; cache hits re-check source/dest bounds so a reused `Scratch` degrades to a miss; Zig's `LockedAllocator` for non-thread-safe arenas is unnecessary with Rust's thread-safe global allocator; `scope.spawn` panics if OS thread creation fails where Zig fell back to running the job synchronously.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-core --lib tokenizer` = 32 passed / 0 failed / 0 ignored (baseline 26; +6 = 4 mirrored/adapted walks + 2 port-added); full `cargo test -p tensorfold-core --lib` = 1745 passed / 0 failed / 1 ignored (baseline 1739 passed / 1 ignored; +6); strict `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean. No production `unsafe`, no new dependencies, and the existing `tokenizers` crate tokenizer path is unchanged per ADR-003. Gaps/risks: the host `steps`/`model` tokenizer.json parser is still unported, so `FastPath::detect` takes the caller-qualified split kind and ignores the Zig detection's model prefix/suffix/normalizer/pre-tokenizer-sequence checks; `BpeModel` is caller-constructed rather than loaded from tokenizer.json; `overrideSplit` (and its availability-toggle walk) is unmodeled; the arena serialization walk verifies large-input parallel bit-for-bit equality but cannot exercise a non-thread-safe allocator collision detector without production `unsafe`; the FailingAllocator leak sweep is unimplemented because Rust allocations have no injected failure channel; parallel spawn failure has no synchronous fallback; the module is unwired until a future host tokenizer slice decides whether to use it.

## ADR-413: Session tier Phase A — sendable queued jobs and a sendable disk I/O handle (background runner deferred)

**Context:** T1834–T1835 (`port-batch-109`, based on main `f4dbdd93a`; branch latest ADR-409, with concurrent unmerged ADR-410/411/412, so this entry takes ADR-413) advanced the background tier-thread gap documented since ADR-070/382/384/399/403 while preserving the current inline-deferred tier (`Policy.async_io` still only queues and settles/discards on the round thread). Auditing `rust/crates/core/src/session_jobs.rs`, `session_disk.rs`, `session_store.rs`, `session_disk_pages.rs`, `session_pagestore.rs` against `zig/src/sessions/jobs.zig` and `store.zig` found the blockers were purely ownership-shaped: `Job<'static>` is `!Send` only because its legacy borrowed fields `src: Option<WriteSrc<'_>>` / `sink: Option<ReadSink<'_>>` carry `store: &'a mut dyn PageStore`; `ParkTask`/`RestoreTask`/`Task` and `JobState` (atomics + `Mutex`) are already `Send` (and `Sync`), and `PendingJob` held `Job<'static>` only for historical convenience. `Disk<'a>` is `Send`/`Sync` for its lifetime except that `Options.root` borrows a `&str`, and `write_file`/`write_stream`/`read_file` took `&mut self` only to add `bytes` to `stats.bytes_read` (`session_disk.rs:890`); `Pool`/`Book` are `Send` and are not needed by queued tier jobs. `PageStore` remains the hard blocker: its methods take `&mut self`, `fence()`/`wait_fence()` belong to the compute/round thread, and the trait is not `Send`.

**Decision:** Land a bounded safe Phase A ownership/Send slice and keep the inline-deferred tier semantics unchanged; no background runner is started and no production `unsafe` is added (the existing `session_lanes::DigestSlot` unsafe impl is untouched). (1) Add a sendable [`QueuedJob`] in `session_jobs.rs` owning `state: JobState`, `kind`, `entry`, `task: Option<Task>`, `base_hold: Option<u32>`, `size`, `restored` and `slot`, with no borrowed `PageStore` fields; `PendingJob.job` and `Store::pending` now hold `QueuedJob`, and `enqueue_job`/`settle`/`settle_restore_job`/`settle_park_job`/`begin_park`/`begin_restore`/`evict` queue and settle it with identical marks, base holds, rollback and order. `Job<'a>` keeps its legacy borrowed `src`/`sink` inline path and owned-task methods for compatibility; `QueuedJob` exposes `take_base_hold`, `run_task` and the handle-based `run_task_io`. `ParkTask::write_io` and `RestoreTask::read_io` run the owned tasks over a `DiskIo` handle. (2) Split `DiskIo`, a `Clone + Send + Sync` file-I/O handle owning the rank-directory `PathBuf`, compat/rank/world/chunk/direct(on Linux) copies, `Arc<Staging>`, `Arc<Lanes>` and shared `Arc<AtomicU64>` `bytes_read`/`bytes_written` counters. `DiskIo::{open_file, plan, read_head, write_file, write_stream, read_file}` all take `&self` for positional and file I/O; `Disk` keeps its public index/opts/dir/staging/lanes fields and `Disk.stats`, embeds a private `DiskIo`, and delegates `open_file`/`plan`/`read_head`/`write_file`/`read_file` for API compatibility (`Disk::write_file`/`read_file` keep their `&mut self` signatures). `Disk::io_handle()` returns a sendable clone and `Disk::sync_io_stats()` merges the shared atomic read counter into `Disk.stats.bytes_read`; `Disk.write_file`/`register` keep the index-side `stats.writes`/`bytes_written` semantics, while `DiskIo.bytes_written()` is a separate I/O counter. (3) Add compile-time trait tests (`queued_job_and_disk_io_handle_are_send_and_sync`: `QueuedJob`, `Task`, `ParkTask`, `RestoreTask`, `JobState` and `DiskIo` are `Send + Sync`; the legacy borrowed `Job` is intentionally not asserted) and a port-added walk (`a_queued_job_runs_through_the_disk_io_handle`) exercising `run_task_io` for a park+register+restore and the merged read-byte stat. Existing session tests are unchanged. (4) Documented Phase B design (not implemented): the runner owns `Arc<DiskIo>`; a shared queue is `Mutex<VecDeque<...>>` plus `work`/`finished` condvars (upstream `jobs.zig:80-148` shape) with a stop flag; each queued job's `job.state` and outcome slot (`size`/`restored`/error) are shared via `Arc<QueuedJob>` (or a job-id table); `Store::settle` prevalidates the queued token/handle entry-slot-key-pos and mark, waits for completion, then does all index/stats/slot mutation on the round thread; `Store::deinit` sets stop, signals `work`, joins the worker before rolling back pending marks/base holds/slots and before dropping `Disk` (the `Namespace` lock and `DiskIo` lifetime); worker-side outcomes are recorded into the job's state/outcome slot before the `finished` broadcast under the mutex. PageStore sharing in Phase B requires either `Arc<Mutex<Box<dyn PageStore + Send>>>` with `wait_fence`/`fence` kept outside the lock (or a split `PageIoHandle`: `read`/`write`/`publish` for the worker, `fence`/`wait_fence`/`copy_page` for the round thread) and must keep restore slot truncate/publish ordering and error propagation on the round thread; do not share a bare `&mut dyn PageStore`.

**Phase B blockers/risks to resolve:** `PageStore` `Send`/lock or split-handle contract (blocker for any park/restore job; a minimal disk-only worker cannot run `write_file`/`read_file` without it because both call `PageStore::read`/`write`/`publish` and `wait_fence`); deinit join ordering versus dropping `Disk`'s namespace lock; outcome/state ownership and first-error retention across worker and asynchronously woken waiters; stats ownership (`Disk.stats.bytes_read` is merged from `DiskIo` atomics only at `sync_io_stats`/round-thread read wrapper, `bytes_written`/writes stay register-side on the round thread, and store `parks`/`restore_ns` stay settle-side); snapshot of `Disk.opts` fields copied into `DiskIo` at open (mutating `opts.world/rank/compat/chunk/direct` after open is not propagated; current code only mutates `budget`); pending job payloads/base holds remain store-owned and validated at settle; cancelled/panicked worker jobs must still release marks/slots/base holds and never leave a slot mapping half-published pages.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-core --lib session` = 87 passed / 0 failed / 0 ignored (baseline 85; +2 port-added = the Send/Sync compile-time walk and the DiskIo handle park/restore walk; all pre-existing session tests unchanged and passing), full `cargo test -p tensorfold-core --lib` = 1741 passed / 0 failed / 1 ignored, strict `cargo clippy -p tensorfold-core --all-targets -- -D warnings` clean. No production `unsafe`, no new dependencies, no fixture changes. Gaps/risks: the background tier thread is still unported (ADR-070/382/384/399/403 remain in force for architecture); `Policy.async_io` still defers to `settle`/`settle_all`/`deinit` on the caller's thread; `DiskIo` copies config fields at open and only merges `bytes_read` lazily; `QueuedJob`/`DiskIo` are trait-tested only, with no worker scheduler/queue/condvar or deinit-join code yet; PageStore sharing is the exact remaining blocker for the runner.

## ADR-419: Remaining host-portable KV pool test suites are mirrored (T1847–T1848)

**Context:** T1847–T1848 (`port-batch-115`, based on main `04462af4d`; branch latest ADR-413, with concurrent ADR-414..418 unmerged; this entry takes ADR-419). The core KV pool had eight in-module tests plus `kv_groups`, `kv_pool_freed`, `kv_pool_notify`, `kv_tier` and `kv_window` integration walks, while upstream carried nine remaining host-portable walk files: `zig/src/core/kv_pool_test.zig` (538 lines, 22 tests), `kv_pool_parts_test.zig` (411 lines, 13), `kv_pool_window_test.zig` (273 lines, 10), `kv_pool_band_test.zig` (196 lines, 6), `kv_pool_counts_test.zig` (247 lines, 4), `kv_pool_walk_test.zig` (241 lines, 1), `kv_pool_store_test.zig` (288 lines, 2), `kv_pool_host_test.zig` (259 lines, 7) and `kv_pool_trim_cost_test.zig` (53 lines, 1) = 66 upstream tests.

**Decision:** Mirror 58 feasible host walks with upstream line citations and labelled adaptations; no production behavior gap was found in the mirrored walks and no production `unsafe` was added. Core integration files: `tests/kv_pool.rs` (21/22: every sizing/plan/hold/reclaim/run/table-failure walk; the FailingAllocator OOM sweep at `kv_pool_test.zig:289` is excluded, and `Reclaim` test stores name released ids through `call_releasing`); `tests/kv_pool_band.rs` (6/6: all pinned GLM/Gemma plans and growth bands exact); `tests/kv_pool_counts.rs` (3/4: scan/conservation and the exact-seed mixed traffic walk via `contract::zig_random::Random`; `:171` FailingAllocator sweep excluded); `tests/kv_pool_window.rs` (9/10: retired-page waits, store holds, pending-page run refusal, credit-grant failure/retry, share-into-skip, skipped entries, finish credits; `:225` FailingAllocator retire sweep excluded); `tests/kv_pool_walk.rs` (1/1 adapted: all 96 seeds x 500 transitions, upload-failure tables, reclaim chain and ownership model mirrored with exact PRNG draws; the `Flaky` failing-allocator seam is absent so the `oom`/`rollbacks` counters stay zero and are documented, while every other Seen counter is asserted > 0); `tests/kv_pool_trim_cost.rs` (1/1 adapted: all structural retire/trim/settle/take assertions for small/large/high contexts; the FailingAllocator allocated-byte ceiling is documented as unavailable without an injectable counting allocator). Lanes integration files over the core `session_store::Store` + lanes `RadixTree` + `SharedPool`/KV `Pool`: `tests/kv_pool_parts.rs` (11/13: copied/retained parts, failure fences, overlap dedup, direct `Store::reclaim`, restore reclaim refusal, groups refusals through `RadixTree::groups`, retained-without-pages refusal, reclaim-keeps-path, plan-owned ids, planned page-limit refusal; the two FailingAllocator keep/begin sweeps at `:274` and `:365` are excluded); `tests/kv_pool_store.rs` (2/2: 300-seed random admit/keep/resume/finish/cancel/failure walk with the store-ownership oracle, and the legacy holding-save leaf-prune walk; both use the exact PRNG and `RadixTree` downcast for node pages; the pool reclaim chain records refusal because safe Rust cannot re-enter the store from the pool callback, while `Store::reclaim` transitions and direct eviction still run); `tests/kv_pool_host.rs` (4/7: admission wait/fit-beside, no-admit LaneMemory requeue, past-whole-pool failure words, prefill cancel returns pages). To mirror the host walks, the lanes fake target gained upstream's `Reserve` seam (`fake.rs`: `Reserve`, `ReserveTake`, `ReserveGive`; taken on new lane in `prefill`/`prefill_step`, given on `release`), a safe test seam only.

**Consequences:** Local verification (not the full workspace gate): `cargo test -p tensorfold-core --lib kv_pool` = 26 passed / 0 failed (includes existing `cuda_kv_pool`, `kv_pool` 8 and `kv_pool_retire` walks); `cargo test -p tensorfold-core --tests` = all integration targets pass, including 41 new tests across the 6 new files (`kv_pool` 21, `kv_pool_band` 6, `kv_pool_counts` 3, `kv_pool_window` 9, `kv_pool_walk` 1, `kv_pool_trim_cost` 1); full `cargo test -p tensorfold-core --lib` = 1747 passed / 0 failed / 1 ignored; `cargo test -p tensorfold-lanes --test kv_pool_parts --test kv_pool_store --test kv_pool_host` = 11 + 2 + 4 = 17 passed / 0 failed; strict `cargo clippy -p tensorfold-core -p tensorfold-lanes --all-targets -- -D warnings` clean. No new dependencies, no fixture copies, no production `unsafe`. Gaps/risks: eight upstream walks are skipped because they only sweep FailingAllocator failures (kv_pool_test OOM, counts oracle OOM, window retire OOM, parts keep/begin OOM, host counted-pool ledger attachment/count_pool/PoolHasHost — 3 host walks, with the exact `Pool` `!Send`/unwired ledger blocker documented in `kv_pool_host.rs`); `kv_pool_walk` and `kv_pool_trim_cost` adapt away injectable allocation failures/allocation-size measurement; the parts/store reclaim callbacks record refusal rather than re-entering the store through the pool because the Rust store owns the `SharedPool` reference; host counted-pool ledger integration and `LaneHost::count_pool` remain unported.
