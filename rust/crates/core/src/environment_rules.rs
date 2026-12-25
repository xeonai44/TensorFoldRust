//! The reviewed environment rules, converted exactly from the source texts.
//!
//! Part of the port of `zig/src/platform/environment.zig` and its
//! `environment_safe_rules.zig`, `environment_dsv41_rules.zig` and
//! `environment_inkling2_rules.zig`.

use crate::environment::{ALIAS_RETIRE, Kind, Rule, Scope};

#[allow(unused_imports)]
use crate::environment::Error;

pub static STOCK_RULES: [Rule; 234] = [
    Rule {
        name: "TF_X_PROBE_CACHE",
        scope: Scope::Cuda,
        kind: Kind::Word,
        words: &["0", "1", "verify"],
        forms: "0 (off), 1 (use a kept identity probe) or verify (run the probe again and compare it with the record)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_X_PROBE_CACHE_DIR",
        scope: Scope::Cuda,
        kind: Kind::Path,
        forms: "a path without control characters to the folder the probe records are kept in (default ~/.cache/tensorfold/x-start-probe)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_TP_HOST_SYNC",
        scope: Scope::Metal,
        kind: Kind::Flag,
        blank_default: false,
        forms: "0 or 1 (default 0; both Flash Next TP ranks use CPU publication and shared-event command buffers)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_INK2_GPU_TOKENS",
        scope: Scope::Metal,
        kind: Kind::Flag,
        blank_default: false,
        forms: "0 or 1 (default 0; 1 enables Inkling plain decode GPU token flights)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_INK2_PREFILL_1024",
        scope: Scope::Metal,
        kind: Kind::Flag,
        blank_default: false,
        forms: "0 or 1 (default 0 keeps 256-row Inkling 2 Mini Metal prompt chunks; 1 takes 1024-row chunks)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CUDA_PREFILL_TRACE",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; one CUDA Qwen prompt stage ledger)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_INK2_ROUND_TRACE",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; one exact accepted-path receipt per Inkling lane round)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_KOLIBRI_GRAPHS",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1; 0 runs Kolibri-1's one-row decode steps and multi-row decode rounds eager, with the same tokens)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_KOLIBRI_COUNTERS",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; 1 counts Kolibri's launches per layer, host side, and runs steps and rounds eager)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CUDA_POOL_AFTER_WARMUP",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        blank_default: false,
        forms: "0 or 1 (default 0; size an idle Qwen DFlash2 device pool after warm-up)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_KV_HOST_GIB",
        scope: Scope::Cuda,
        kind: Kind::U64,
        min: 1u64,
        max: (u64::MAX >> 30),
        forms: "positive whole GiB fitting an unsigned 64-bit byte count; blank or unset: one full KV window",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_METAL4",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_FLAT_GLUE",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_QK",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_GPU_SEEDED_DRAW",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 arms the GPU seeded sampler's binary64 polynomials over host libm; default 0 keeps seeded sampling on the host)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CACHE_EVICT",
        scope: Scope::Common,
        kind: Kind::Word,
        words: &["main", "decayed_resume"],
        forms: "main or decayed_resume (default main)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_BATCH_DRAWS",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        blank_default: false,
        forms: "0 or 1 (0 restores per-stream Flash Next row draws; default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN35_ATTN_ALL_ROWS",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; 1 runs exact all-length BF16 rows for multi-row Qwen decode windows)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CUDA_QWEN_PROMPT_STAGES2",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; exact two-stage GB10 Qwen affine-4 prompt tiles at N5120 K17408 or K6144)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CACHE_WHY",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (1 adds tensorfold.prompt_cache to each reply: why its prompt resumed no further)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_EXPLAIN",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; one chosen kernel/path line per operation group and shape class)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_STARTUP_RECEIPT",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (opt-in startup and first completion receipts)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_SHARED_PRICE_LOG",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (1 logs the shared plain price, a line a round)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_DEVICE_CHECK",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (0 skips serve's device-profile check; default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_REQUEST_LOG_REPLIES",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (1 also records each finished reply in TENSORFOLD_REQUEST_LOG's file; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_VIDEO_TOKENS",
        scope: Scope::Common,
        kind: Kind::U64,
        forms: "a nonnegative whole video-token budget (default 16384; unsigned 64-bit count)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_MAX_PDF_PAGES",
        scope: Scope::Common,
        kind: Kind::Positive,
        forms: "a whole number from 1 to 4294967295 (capped by --vision-max-images)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_PARALLEL",
        scope: Scope::Common,
        kind: Kind::Parallel,
        trim: " \t",
        min: 1u64,
        max: 4096u64,
        forms: "a whole number from 1 to 4096, or auto (up to 8 lanes; the --parallel flag wins when present)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_PRESSURE_CACHE_PERCENT",
        scope: Scope::Common,
        kind: Kind::Percent,
        trim: " \t",
        forms: "a whole percentage from 0 to 100",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_PREFIX_WAIT_MS",
        scope: Scope::Common,
        kind: Kind::U32,
        trim: " \t",
        first_digit: true,
        forms: "whole milliseconds from 0 to 4294967295 (0 disables waiting)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_PRIORITY_AGE_MS",
        scope: Scope::Common,
        kind: Kind::U32,
        trim: " \t",
        first_digit: true,
        forms: "whole milliseconds from 0 to 4294967295 (0 keeps foreground-first FIFO)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_RESTORE_PREFETCH",
        scope: Scope::Common,
        kind: Kind::U64,
        trim: " \t",
        first_digit: true,
        forms: "a whole unsigned 64-bit read count (0 disables reading ahead; capped at 65536)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_RESTORE_PREFETCH_GIB",
        scope: Scope::Common,
        kind: Kind::U64,
        trim: " \t",
        first_digit: true,
        forms: "a whole unsigned 64-bit GiB count (capped at 16777216)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_RESTORE_PREFETCH_MS",
        scope: Scope::Common,
        kind: Kind::U64,
        trim: " \t",
        first_digit: true,
        forms: "whole unsigned 64-bit milliseconds (capped at 1099511627776)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_PULL_CONNECT_SECONDS",
        scope: Scope::Common,
        kind: Kind::Positive,
        trim: " \t",
        forms: "whole seconds from 1 to 4294967295 (pull's connect timeout; default 30)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_PULL_STALL_SECONDS",
        scope: Scope::Common,
        kind: Kind::Positive,
        trim: " \t",
        forms: "whole seconds from 1 to 4294967295 (pull's no-progress timeout; default 60)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_TOOL_ID_KEY_FILE",
        scope: Scope::Common,
        kind: Kind::Path,
        forms: "a path without control characters to a file only its owner can read, holding at least 32 key bytes",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_RANK_SECRET_FILE",
        scope: Scope::Common,
        kind: Kind::Path,
        forms: "a path without control characters to a file only its owner can read, holding 32 bytes to 4 KiB of key",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_CUDA_KERNELS",
        scope: Scope::Cuda,
        kind: Kind::Path,
        forms: "a captured kernel set's folder without control characters, or native for the engine's own kernels",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_NCCL_LIB",
        scope: Scope::Cuda,
        kind: Kind::Path,
        forms: "an NCCL library path without control characters, or blank for libnccl.so.2",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CUDA_DEVICE",
        scope: Scope::Cuda,
        kind: Kind::Device,
        trim: " ",
        forms: "a whole GPU ordinal from 0 to 4294967295, or empty for the default",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CUDA_SCHED",
        scope: Scope::Cuda,
        kind: Kind::Word,
        trim: " \t",
        words: &["auto", "spin", "yield", "blocking"],
        forms: "auto, spin, yield or blocking (how the host waits for the GPU; unset keeps the driver's auto)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CUDA_SEGMENTS",
        scope: Scope::Cuda,
        kind: Kind::Segments,
        trim: " ",
        forms: "a whole number from 1 to 4, or empty for the default",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CUDA_CARVEOUT",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (1 puts the KV caches in GB10's display memory first)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CUDA_CARVEOUT_SOURCE",
        scope: Scope::Cuda,
        kind: Kind::Word,
        words: &["drm", "daemon"],
        forms: "drm or daemon, or empty for drm: where the reservation comes from",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CUDA_CARVEOUT_SOCKET",
        scope: Scope::Cuda,
        kind: Kind::Path,
        forms: "a socket path without control characters to the daemon; empty for /run/dispram/dispram.sock",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CUDA_CARVEOUT_KEY",
        scope: Scope::Cuda,
        kind: Kind::Path,
        forms: "the daemon protocol key without control characters; empty for kindlingai_1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CUDA_CARVEOUT_KEY_FILE",
        scope: Scope::Cuda,
        kind: Kind::Path,
        forms: "a path without control characters to a file whose first line is the daemon's key; empty for none",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CUDA_CARVEOUT_MIB",
        scope: Scope::Cuda,
        kind: Kind::Mib,
        forms: "a positive whole MiB count fitting a native byte size, or empty for 1792 MiB",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DENSE_PROMPT_BF16",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DRM_CARD",
        scope: Scope::Cuda,
        kind: Kind::Path,
        forms: "a device path without control characters to a DRM card; empty for /dev/dri/card0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_MTP_DRAFTS",
        scope: Scope::Cuda,
        also: Some(Scope::Metal),
        kind: Kind::U32,
        forms: "a whole number from 0 to 4294967295 (clamped to the drafter's window)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSPINE_WINDOW",
        scope: Scope::Cuda,
        kind: Kind::Size,
        min: 16u64,
        max: 8192u64,
        forms: "a whole row count from 16 to 8192, at most the DSpine drafter's own sliding_window",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DRAFT_NODES",
        scope: Scope::Cuda,
        kind: Kind::Size,
        forms: "a whole nonnegative native-size node count (capped by the drafter's window)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QMMF_HALF_BELOW",
        scope: Scope::Cuda,
        kind: Kind::Size,
        forms: "a whole nonnegative native-size block count (0 disables half tiles)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DENSE_DECODE_GRAPH",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (1 enables decode step CUDA graphs in cuda_dense; default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QMMF_HALF_BN",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (1 adds FP4, FP8 and FP8G half tiles below two blocks an SM; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "NCCL_GRAPH_FILE",
        scope: Scope::Cuda,
        kind: Kind::Path,
        forms: "a path without control characters to an NCCL topology graph XML file",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_MEMORY_RESERVE_GIB",
        scope: Scope::Cuda,
        kind: Kind::Real,
        forms: "a finite GiB amount (the HIP admission's floor and the memory's size still bound it)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_HIP_MEMORY_LIMIT_GB",
        scope: Scope::Cuda,
        kind: Kind::Real,
        forms: "a finite GiB amount (the HIP admission still fits its byte count in a 64-bit size)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_KEEP_LATE",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q35_GROUP_PROJ",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (1 groups same-input ModelOpt decode projections in one launch; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_KV_PAGE_TEST",
        scope: Scope::Cuda,
        kind: Kind::Size,
        min: 1u64,
        max: 2147483647u64,
        forms: "a whole page size from 1 to 2147483647 (unset: off)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_KV_SNAPSHOT_GPU",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; 1 keeps shared-prefix snapshots on the device)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_COST_KEY_TRACE",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_TIMING",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_LORA_CACHE_MIB",
        scope: Scope::Cuda,
        kind: Kind::Mib,
        forms: "a positive whole MiB count fitting a native byte size, or empty for 4096 MiB: what MOSS-Image's cached runtime LoRAs may hold on the device",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_LORA_DIR",
        scope: Scope::Cuda,
        kind: Kind::Path,
        forms: "a folder without control characters holding MOSS-Image's runtime LoRAs (default: the checkpoint's loras folder)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_NO_TREES",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; 1 keeps the CUDA drafter's chains only)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DFLASH_QL_SPAN",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; 1 drafts a ModelOpt NVFP4 or FP8 head over the DFlash2 spans)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DFLASH_GRAPH",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; 1 replays DFlash2 holds and live absorbs from CUDA graphs)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_DRAFT_FULL_HEAD",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1; 0 restores the split head for a mixed-width DFlash2 hold)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_GRAPH_STATS",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; 1 prints per-width DFlash2 hold graph counters at shutdown)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_MTP_TREES",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; opt in to sampled MTP tree drafting)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_MTP_BATCH",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1; 0 keeps one stream at a time)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_POOL_LOG",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_POCKET_OFF",
        scope: Scope::Cuda,
        kind: Kind::Path,
        forms: "all, or a list of layer:neuron pairs without control characters (default off)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_TAIL",
        scope: Scope::Cuda,
        kind: Kind::Word,
        words: &["off"],
        forms: "off (default: each nudged sequence's tail rows)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_BYTEHINGE_EMBED",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; lossless device embedding for dense Qwen3.8-27B ModelOpt NVFP4)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_GEMM",
        scope: Scope::Cuda,
        kind: Kind::Word,
        words: &["narrow"],
        forms: "narrow (default: 128x128 tiles)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_ROWS_SECOND_SIGHT",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (1 writes a chained page only after its second keep; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_LEARN_RECLAIM_OTHERS",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (1 counts every learned identity under the root against the cap and reclaims the least recently opened; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_ROWS_RAM_CACHE_FLOOR_MIB",
        scope: Scope::Common,
        kind: Kind::Size,
        min: 1u64,
        max: (u64::MAX / (1024 * 1024)),
        forms: "whole MiB of free memory required to retain checked SSD payloads in RAM (unset: cache off)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_IMPRINT_MIN_TOKENS",
        scope: Scope::Common,
        kind: Kind::U32,
        first_digit: true,
        forms: "a whole minimum persisted token position from 0 to 4294967295 (0 disables the floor)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_IMPRINT_MIN_NEW_TOKENS",
        scope: Scope::Common,
        kind: Kind::U32,
        first_digit: true,
        forms: "a whole minimum new token delta from 0 to 4294967295 between incremental imprint writes (0 disables)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_IMPRINT_MIN_TURNS",
        scope: Scope::Common,
        kind: Kind::U32,
        first_digit: true,
        forms: "a whole minimum request turn count from 0 to 4294967295 between incremental imprint writes (0 disables)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_PROMPT_INTERMEDIATE",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q35_DFLASH_ABSORB_BATCH",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q35_DFLASH_TRACE",
        scope: Scope::Cuda,
        kind: Kind::Path,
        forms: "a JSONL output path without control characters (unset or blank: no DFlash proposal trace)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_LFM2_KV_PAGES",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (unset leases pool pages)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_LFM3_KV_PAGES",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (unset leases pool pages)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_UNIFIED_HOST_COUNTS",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (an integrated GPU on Linux: 1 counts /proc/meminfo, 0 the CUDA pool)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_ROCE_GID_INDEX",
        scope: Scope::Cuda,
        kind: Kind::U32,
        forms: "a whole GID index from 0 to 2147483647",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN35_CHUNK_SOLO",
        scope: Scope::Cuda,
        kind: Kind::Size,
        forms: "a solo prompt pass's rows, 4096 (off) or 8192",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_ROCE_HCA",
        scope: Scope::Cuda,
        kind: Kind::Names,
        max: 2u64,
        forms: "one or two RDMA device names, comma-separated (the RoCE all-gather stripes over at most two)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DRAMA_PREFILL_ROWS",
        scope: Scope::Drama3,
        kind: Kind::U32,
        trim: " ",
        forms: "whole prompt rows a chunk, 1 through 1024 (checked when a Drama 3 checkpoint opens)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DRAMA_REFERENCE_CACHE",
        scope: Scope::Drama3,
        kind: Kind::U32,
        trim: " ",
        forms: "kept reference states, 0 (off) through 16 (checked when a Drama 3 checkpoint opens)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN4_PROFILE",
        scope: Scope::Metal,
        kind: Kind::U64,
        forms: "a whole decode-token count (default 0, off; 1 reports every 64 tokens)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_PLE_READAHEAD",
        scope: Scope::Metal,
        also: Some(Scope::Cuda),
        kind: Kind::Flag,
        forms: "0 or 1 (0 stops advising Qwen4 PLE rows' pages ahead of the reads; default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_COPY_ROWS",
        scope: Scope::Metal,
        kind: Kind::U32,
        forms: "a whole number from 0 to 4294967295 (0 disables copied rows)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_KV_GROW",
        scope: Scope::Metal,
        kind: Kind::U32,
        multiple: 16u64,
        blank_default: false,
        forms: "0 (off, the default) or a row count that is a multiple of 16, at most 4294967280",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_DRAFT_SLOTS",
        scope: Scope::Metal,
        kind: Kind::U32,
        forms: "a whole number from 0 to 4294967295 (clamped to the current stream bounds)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_PHASE_TRACE",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 logs drafted-round GPU/host timestamps; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_DFLASH_ADAPTIVE_BLOCK",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 lets a lone Qwen3.8-27B stream's DFlash2 block take 8 or 16 rows from its landed depth; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_DFLASH_ABSORB_BATCH",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; 1 absorbs a shared round's DFlash2 taps for all streams in one pass)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HEAD_GEOMETRY",
        scope: Scope::Metal,
        kind: Kind::Size,
        forms: "a whole nonnegative native-size geometry count",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_PROMPT_ROWS",
        scope: Scope::Metal,
        kind: Kind::Prompt,
        forms: "a multiple of 16 from 128 to 2048 for native serving",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_ANE_COLUMNS",
        scope: Scope::Metal,
        kind: Kind::U32,
        forms: "a whole column count from 0 to 4294967295 (0 disables the share)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_LFM3_METAL_WARM_TURNS",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_METAL4",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (0 keeps Metal 3; 1 sends the work of a family that supports it through Metal 4 on macOS 26 and later, the default for DeepSeek-V4.1 there)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_METAL4_TIMELINE",
        scope: Scope::Metal,
        kind: Kind::U32,
        forms: "a whole round count from 0 to 4294967295 (0, the default, stamps nothing; n stamps every stage of n rounds of each kind on a Metal 4 queue and logs them)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_SCALE_INDEX",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (0: Flash Next's 4-bit expert kernels read the stored scales and biases, not their 16-bit index)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "GLM_EHPROJ_NAX",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (0 serves GLM's MTP eh_proj on the scalar kernel)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "GLM_ROUND_PROF",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1: GLM-5.3-Flash's server logs a window and host-phase summary when streams end)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "GLM_DRAFT_HEAD_Q4",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 quantizes an 8-bit/64 GLM lm_head into an in-memory 4-bit/64 MTP draft head at load)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_GROUPED_ROWS",
        scope: Scope::Metal,
        kind: Kind::Size,
        forms: "0 (never) or the rows, 1 to 32, from which a window's experts run grouped",
        max: 32u64,
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FN_GX_GATEUP_MB2",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1: Flash Next's grouped gate/up decodes an expert's weights once for two rows; same output bits)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FN_SSD_FORECAST",
        scope: Scope::Metal,
        kind: Kind::U32,
        max: 2u64,
        forms: "0 disables Flash Next SSD forecasts, 1 forecasts normally (default), 2 adapts to reader progress",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FN_GX_SHARED",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1 on M3-family Metal, 0 elsewhere; eligible Flash Next shared rounds keep the per-row kernels' bits)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "GLM_POOL_TOKENS",
        scope: Scope::Metal,
        kind: Kind::U32,
        trim: " \t",
        first_digit: true,
        min: 1024u64,
        max: 4294967231u64,
        forms: "a whole number of tokens from 1024 to 4294967231 (unset or blank: the --context window)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN27_MESSAGE_STARTS",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 keeps prompt states at a chat request's latest message starts; unset or blank is 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN27_SLOT_RESUME",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (0 stops slot 0 resuming a later prompt; unset or blank keeps it on)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN27_SHARED_PREFIX",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (0 keeps the 27B's cached keys on the tail kernel before M5; unset or blank is 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN27_METAL_KV_PAGES",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 puts the 27B's keys and values in core-pool pages; unset or blank is 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_MTP_GPU_PICK",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 fuses the 27B MTP absorb and picks drafts on the GPU; unset or blank is 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN27_JOIN",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 runs a window's rows in pairs in the 27B's decode tail before M5; unset or blank is 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_Q27_IDLE_RELEASE",
        scope: Scope::Metal,
        kind: Kind::U32,
        first_digit: true,
        max: 86400u64,
        forms: "whole quiet seconds from 0 through 86400 (default 0; weights stay wired)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN27_TIED_HEAD",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 lets a dense Qwen with a tied head load, its head read from the embedding; unset or blank is 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_MTP_PLAIN_GUARD",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 enables plain-round guard alongside MTP; unset or blank is 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_MTP_BITS",
        scope: Scope::Metal,
        kind: Kind::U32,
        only: &[4u64, 16u64],
        first_digit: true,
        forms: "4 or 16 (MTP weight bits; unset or blank defaults to 4)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN35_METAL_SERIAL",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 keeps serial dispatch, separate projections and host greedy draws; unset or blank is 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN35_METAL_KV_PAGES",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 puts the streams' keys and values in core-pool pages; unset or blank is 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_INKLING2_PREFILL_CHUNKS",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; skip undrawn prompt logits and defer waits to host-read boundaries)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_INK2_PROF",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 logs Inkling 2 Mini Metal decode GPU stage timings and host counts every 64 steps; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_INKLING2_DRAFT_HEAD_Q4",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 quantizes Inkling 2 Mini's draft head to 4-bit affine groups of 64 at load when memory allows; target verification keeps BF16; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_INKLING2_BATCH_RESET",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 batches Inkling 2 Mini's reset bank copies and cached attention-reset rows without changing their arithmetic; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_INKLING2_FEWER_LAUNCHES",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; 1 fuses Inkling 2 visit projections and decode role gates into fewer launches)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN35_CHUNK",
        scope: Scope::Metal,
        kind: Kind::Size,
        min: 1u64,
        forms: "whole prompt rows a prefill pass, 1 to the served context window (default 128)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_UOCR_GROUPED_PROMPT",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 groups Unlimited-OCR-2 prompt projections by expert with unchanged output bytes; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_RANK",
        scope: Scope::Glm,
        kind: Kind::U32,
        forms: "a whole rank from 0",
        flag: Some("--rank"),
        retire: Some(ALIAS_RETIRE),
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_WORLD",
        scope: Scope::Glm,
        kind: Kind::U32,
        forms: "a whole world size from 1",
        flag: Some("--tp"),
        retire: Some(ALIAS_RETIRE),
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_MINIMAX_RANK",
        scope: Scope::MinimaxM3,
        kind: Kind::U32,
        forms: "a whole rank from 0",
        flag: Some("--rank"),
        retire: Some(ALIAS_RETIRE),
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_MINIMAX_WORLD",
        scope: Scope::MinimaxM3,
        kind: Kind::U32,
        forms: "a whole world size from 1",
        flag: Some("--tp"),
        retire: Some(ALIAS_RETIRE),
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_NEMOTRON_RANK",
        scope: Scope::Nemotron,
        kind: Kind::U32,
        forms: "a whole rank from 0",
        flag: Some("--rank"),
        retire: Some(ALIAS_RETIRE),
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_NEMOTRON_WORLD",
        scope: Scope::Nemotron,
        kind: Kind::U32,
        forms: "a whole world size from 1",
        flag: Some("--tp"),
        retire: Some(ALIAS_RETIRE),
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_LORA_ZERO_SKIP",
        scope: Scope::Cuda,
        also: Some(Scope::Metal),
        kind: Kind::Flag,
        blank_default: false,
        forms: "0 or 1 (default 0; 1 skips zero ranks in Nemotron's learned-change output)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_HOST_CACHE",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_STARTUP_WARMUP",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1 (GLM on Metal drains residency and warms served MTP before readiness; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_VISION_HOST",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_VISION_FUSED",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_PROF",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_LINK_WAIT",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_PDL",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_PDL",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_DECODE_W2",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_MERGE_WIDE",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_PROMPT_SPLITK",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_PROMPT_SPLITK_VERIFY",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_PROMPT_COOP",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_INT8_TILES",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_LAZY_SAVE",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN_LAZY_SAVE_VERIFY",
        scope: Scope::Common,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_PROMPT_STEPS",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_SHARED",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_WIDE_EXPERT_TILE",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_DSEL",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_GRAPHS",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_DSCORES",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_GATHER_POST",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_SHARED_EXPERT",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_MOE_DIRECT",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_DFLASH2_LOG",
        scope: Scope::Glm,
        kind: Kind::U64,
        forms: "a whole unsigned 64-bit round count (0 logs no drafts)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_DFLASH_MAX_CTX",
        scope: Scope::Glm,
        kind: Kind::U64,
        forms: "a whole prompt length past which Metal streams draft with the MTP head (default 32768; 0: DFlash2 at every length)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_DRAFT_CONFIDENCE",
        scope: Scope::Glm,
        kind: Kind::Real,
        max: 1u64,
        forms: "a finite chain-chance cut from 0 to 1 (default 0.7 on CUDA, 0.5 on Metal)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_DRAFT_NOISE",
        scope: Scope::Glm,
        kind: Kind::Real,
        forms: "a finite weight of at least 0 for the target's keyed draw in a sampled stream's DFlash2 pick (default 0, off)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_DRAFT_EDGE",
        scope: Scope::Glm,
        kind: Kind::SignedReal,
        forms: "a finite weight for the codebook term in DFlash2's selector score (default 1; 0 and negative values are legal)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_DRAFT_BETA",
        scope: Scope::Glm,
        kind: Kind::PositiveReal,
        forms: "a finite chance temperature above 0 for DFlash2's drafts (default unset, the selector's 1.0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_DRAFT_CUTS",
        scope: Scope::Glm,
        kind: Kind::Pairs,
        max: 16u64,
        blank_default: false,
        forms: "one to 16 comma-separated streams:cut pairs, each a whole stream count of at least 1 and a chain cut from 0 to 1, such as 1:0.3,4:0.5 (default unset: TF_GLM_DRAFT_CONFIDENCE for every pass)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_CONTEXT_CEILING",
        scope: Scope::Glm,
        kind: Kind::U64,
        first_digit: true,
        min: 1u64,
        max: 2147483616u64,
        forms: "a whole token count from 1 to 2147483616 (the window GLM-5.3-Flash may serve in place of config.json's)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_EXPERT_FORM",
        scope: Scope::Glm,
        kind: Kind::Word,
        words: &["classic", "factored"],
        forms: "classic or factored at every width (unset races the two at each width when a build first loads)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_KEEP_SEQS",
        scope: Scope::Glm,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_PROMPT_BF16",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_WINDOW_GRAPH",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_WINDOW_GRAPH_PARITY",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_LANE_PARTS",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_KEEP_INPASS",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_FIRST_EARLY",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_GPU_TOPK",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_BATCH_GDN_WIDE",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_GDN_FUSED",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_GDN_CHAIN_TPR",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_GDN_LANES",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_BATCH_HEADS",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_SAMPLED_HEADS",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_SHARED_SIDE",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_HC_FUSE",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_READOUT_FUSED",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_KEEP_LATE",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (unset or blank leaves it unset)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_DECODE_GRAPH",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_GRAPH_TAIL",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (1 runs a lone verify's tail copies and greedy row best in its window graph; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_SPLIT_DENSE",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_SHARD_HEAD",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_FUSED_SPLIT",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_ATTN_LANES",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_WARM_AHEAD",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_TABLE_WARM",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_GATHER_EARLY",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (1: one pooled n-gram gather a shared pass; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_PROFILE",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_VERIFY_HOST_LOGITS",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_PREFILL_MTP_LEAN",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; 1 keeps only MTP KV/indexer caches during prefill)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_TFQ3_MMA",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0; 1 uses grouped FP16 Tensor-Core MMA kernels for TFQ3 routed MoE prefill)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_DRAFTS",
        scope: Scope::Flashnext,
        kind: Kind::Size,
        forms: "a whole draft count from 0 to the native size maximum (default 6; clamped to 1 through 15)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_DRAFTS_GREEDY",
        scope: Scope::Flashnext,
        kind: Kind::Size,
        forms: "a whole draft count from 0 to the native size maximum (default 8; clamped to 1 through 15)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_GREEDY_WIDE",
        scope: Scope::Flashnext,
        kind: Kind::Size,
        forms: "a whole round width from 0 to the native size maximum (default 4)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_WINDOW_ROWS",
        scope: Scope::Flashnext,
        kind: Kind::Size,
        forms: "a whole row count from 0 to the native size maximum (default the shared round's rows; capped by them)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_WINDOW_CHECK",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        forms: "0 or 1 (1 runs the boot copy-window self-check; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_READOUT_ROWS",
        scope: Scope::Flashnext,
        kind: Kind::Size,
        forms: "a whole row count from 0 to the native size maximum (default 64; 0 never takes the tiles)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_CHUNK",
        scope: Scope::Flashnext,
        kind: Kind::Size,
        min: 1u64,
        max: 16384u64,
        forms: "whole prompt rows a pass, 1 to 16384 (default 3072)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_CHUNK_SOLO",
        scope: Scope::Flashnext,
        kind: Kind::Size,
        max: 16384u64,
        forms: "whole prompt rows a pass with no stream decoding, TF_FLASHNEXT_CHUNK to 16384 (unset: 8192 alone at --parallel 1, else off)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_FACT_ROWS",
        scope: Scope::Flashnext,
        kind: Kind::Size,
        forms: "a whole row count from 0 to the native size maximum (default 64; 0 never takes the tiles)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_KV_PAGE_TEST",
        scope: Scope::Flashnext,
        kind: Kind::Size,
        forms: "a page size the kernels take, whole blocks of the indexer's ratio up to the window (unset: off)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_CONFIDENCE",
        scope: Scope::Flashnext,
        kind: Kind::SignedReal,
        forms: "a finite number (default -0.4)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_PROMPT",
        scope: Scope::Flashnext,
        kind: Kind::Word,
        words: &["rows"],
        forms: "rows for the rows path (unset or blank keeps the plain path)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_API_KEY",
        scope: Scope::Chat,
        kind: Kind::Path,
        trim: " \t\n\r\x0b\x0c",
        forms: "API keys split by commas, without control characters (checked here by tensorfold chat --url)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_DRAFT_HEAD",
        scope: Scope::Flashnext,
        kind: Kind::Word,
        words: &["bf16", "affine4"],
        forms: "bf16 or affine4 (unset or blank keeps affine4, a bf16 language head's draft rows as 4-bit groups of 32; bf16 keeps the rows as stored)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_INDEX_CUDA",
        scope: Scope::Glm,
        kind: Kind::Word,
        words: &["1", "0", "scores"],
        forms: "1 (both kernels), 0 (neither) or scores (scores only; unset or blank is both)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_KV_HOST_GIB",
        scope: Scope::Glm,
        kind: Kind::Real,
        forms: "a finite GiB amount of at least 0 (unset or blank uses one full window and 16 rows a page)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GLM_INDEX_SPLIT",
        scope: Scope::Glm,
        kind: Kind::U32,
        forms: "a whole prompt position from 0 to 4294967295 (split from that position; 0 never splits; default 2048)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_TEMPERATURE",
        scope: Scope::Flashnext,
        kind: Kind::SignedReal,
        forms: "a finite sampling temperature (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_TOP_P",
        scope: Scope::Flashnext,
        kind: Kind::SignedReal,
        forms: "a finite nucleus probability (default 0.95)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_TOP_K",
        scope: Scope::Flashnext,
        kind: Kind::U32,
        forms: "a whole top-k count from 0 to 4294967295 (default 20)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_REPEAT",
        scope: Scope::Flashnext,
        kind: Kind::Size,
        forms: "a whole decode repeat count (default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_SEED",
        scope: Scope::Flashnext,
        kind: Kind::U64,
        blank_default: false,
        forms: "a whole unsigned 64-bit sampling seed (unset keeps sampling off)",
        ..Rule::DEFAULT
    },
];

pub static SAFE_RULES: [Rule; 75] = [
    Rule {
        name: "TF_LOAD_PREFETCH",
        scope: Scope::Common,
        kind: Kind::Size,
        max: 16u64,
        blank_default: false,
        forms: "a whole reader-thread count from 0 to 16 (unset: the caller's default)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_PREFILL_SHARE",
        scope: Scope::Common,
        kind: Kind::PositiveReal,
        max: 1u64,
        forms: "a finite share from 0.01 to 1 (unset or exactly empty uses the caller default; startup enforces the lower bound)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_PREFILL_BUDGET",
        scope: Scope::Common,
        kind: Kind::U32,
        trim: " \t",
        first_digit: true,
        forms: "a whole row budget from 0 to 4294967295 (0 disables the budget)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_PREFILL_POLICY",
        scope: Scope::Common,
        kind: Kind::Word,
        trim: " \t",
        words: &["fcfs"],
        forms: "fcfs (unset, blank, or whitespace: the stock order)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_PREFILL_TOKENS",
        scope: Scope::Common,
        kind: Kind::U32,
        trim: " \t",
        first_digit: true,
        forms: "a whole u32 row count (0: 2048; nonzero values clamped by the reader to 64..16384)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_CUDA_TEST_MLP128",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        blank_default: false,
        forms: "0 or 1 (experimental SM120 MLP128 override; unset: automatic selection)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_NVFP4_DECODE_WARPS",
        scope: Scope::Cuda,
        kind: Kind::Word,
        words: &["1", "4"],
        blank_default: false,
        forms: "1 or 4 decode warps (unset: 4)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_PROMPT_EXPERT_TILE",
        scope: Scope::Flashnext,
        kind: Kind::Word,
        words: &["0", "1", "2"],
        blank_default: false,
        forms: "0 (off), 1 (up projection), or 2 (up and down projections; unset: off)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_LOAD_THREADS",
        scope: Scope::Flashnext,
        kind: Kind::Size,
        min: 1u64,
        max: 32u64,
        blank_default: false,
        forms: "a whole NVFP4 loading-thread count from 1 to 32 (unset: 8; set blank is invalid)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_FLASHNEXT_PLE_IO",
        scope: Scope::Flashnext,
        kind: Kind::Word,
        words: &["mmap", "pread"],
        blank_default: false,
        forms: "mmap or pread (unset: pread on Linux, mmap elsewhere; set blank is invalid)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_CHECKPOINT_SHA256",
        scope: Scope::Flashnext,
        kind: Kind::Path,
        forms: "exactly 64 hexadecimal digits for the checkpoint SHA-256 (unset: hash the checkpoint; the identity reader checks length and digits)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TENSORFOLD_CUDA_MEMORY_LIMIT_GB",
        scope: Scope::Cuda,
        kind: Kind::PositiveReal,
        trim: " ",
        forms: "a finite positive GiB cap whose scaled byte count is at least 1 and below 2^64 (unset or blank: no cap)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_EXPERIMENTAL",
        scope: Scope::Dsv41,
        kind: Kind::Word,
        blank_default: false,
        words: &["deepseek"],
        forms: "deepseek to opt in to the experimental DeepSeek-V4.1 CUDA model",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_DECODE_TP_LANES",
        scope: Scope::Dsv41,
        kind: Kind::U32,
        blank_default: false,
        forms: "a whole decode-TP lane mode (unset: 0; 1 disables drafts, 2 uses oracle drafts, 3 uses DSpark GPU)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_DECODE_TP_PROF_ROWS",
        scope: Scope::Dsv41,
        kind: Kind::Path,
        forms: "space-separated whole u32 row counts without control characters (unset or blank: no extra profile rows)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_KV_CHECK_POOL_TOKENS",
        scope: Scope::Dsv41,
        kind: Kind::U64,
        forms: "a whole unsigned 64-bit KV-check pool-token count (unset: forward 16384)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_KV_CHECK_TOPP",
        scope: Scope::Dsv41,
        kind: Kind::SignedReal,
        forms: "a finite KV-check expert top-p value forwarded to TF_DSV41_EXPERT_TOPP",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_INKLING2_COMMIT_VISITS",
        scope: Scope::Metal,
        kind: Kind::U32,
        only: &[0u64, 4u64, 8u64, 16u64, 48u64],
        forms: "0, 4, 8, 16 or 48 loop visits per forward command buffer (unset or blank: 8)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_INKLING2_EXL3_DIR",
        scope: Scope::Cuda,
        kind: Kind::Path,
        forms: "a directory path without control characters holding real Inkling 2 Small EXL3 pack headers (unset or blank: skip the opt-in host test)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_INKLING2_RELBIAS",
        scope: Scope::Metal,
        kind: Kind::U32,
        min: 0u64,
        max: 1048576u64,
        blank_default: false,
        forms: "0 disables reusable BF16 relative biases, otherwise the first global context length that reuses them (unset: 245761; set blank is invalid)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN27_WINDOW",
        scope: Scope::Metal,
        kind: Kind::U32,
        only: &[16u64, 32u64, 64u64],
        blank_default: false,
        forms: "16, 32 or 64 verification rows (unset: 16; set blank is invalid)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN27_COPIES",
        scope: Scope::Metal,
        kind: Kind::Flag,
        blank_default: false,
        forms: "0 or 1 (unset: device/window/model policy; set blank is invalid)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_QWEN27_LANES",
        scope: Scope::Metal,
        kind: Kind::Flag,
        blank_default: false,
        forms: "0 (serial lone loop) or 1 (lane loop; unset: device/window policy; set blank is invalid)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_MEM_FLOOR_GIB",
        scope: Scope::Cuda,
        kind: Kind::Size,
        forms: "whole GiB of MemAvailable below which the Hy4-flash CUDA loader stops (default 10)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_ENGRAM_DIR",
        scope: Scope::Cuda,
        kind: Kind::Path,
        forms: "a directory path without control characters holding packed Hy4-flash Engram files",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_ENGRAM_MODE",
        scope: Scope::Cuda,
        kind: Kind::Word,
        words: &["nvme", "resident"],
        forms: "nvme or resident (where Hy4-flash's CUDA Engram tables live; default nvme)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_ENGRAM_CACHE",
        scope: Scope::Cuda,
        kind: Kind::U32,
        forms: "a whole number of cached Hy4-flash Engram rows per layer from 0 to 4294967295",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_LAYERS",
        scope: Scope::Cuda,
        kind: Kind::Size,
        forms: "a whole layer count for Hy4-flash (unset: all layers)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_DFLY",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (built-in 5-layer DFly2 speculative drafting on Hy4-flash CUDA; default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_DFLY_FP8_HEAD",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (1 packs DFly2's draft-only lm_head as 1x64 FP8G while verification keeps bf16; default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_DFLY_GRAPH",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (CUDA Graph replay for DFly2 draft steps on Hy4-flash CUDA; default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_SWA_GRAPH",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (CUDA Graph replay for sliding-window decode layers on Hy4-flash CUDA; default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_SHARD_REP",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (1 shards replicated qkv_a and latent_down decode rows across ranks; default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_KV_PAGES",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (paged BF16 KV cache on Hy4-flash CUDA; default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_PROF",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (CUDA-event and wall-clock profiler on Hy4-flash CUDA rank 0; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_COPIES",
        scope: Scope::Cuda,
        kind: Kind::Flag,
        forms: "0 or 1 (verified root/context copy drafting on Hy4-flash CUDA; default follows --no-drafts)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GEMMA4_CHUNK_SOLO",
        scope: Scope::Gemma4,
        kind: Kind::Size,
        forms: "a solo prompt pass's rows, a multiple of 512 up to 4096",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_GEMMA4_ARGMAX_GRAPH",
        scope: Scope::Gemma4,
        kind: Kind::Flag,
        forms: "0 or 1 (1 puts a greedy round's argmax in the target graph; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_MINIMAX_Q8_GROUPED",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 groups MiniMax-M3's 8-bit decode experts; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "XPU_A8_BITS",
        scope: Scope::Xpu,
        kind: Kind::BitWidth,
        forms: "4 or 8",
        ..Rule::DEFAULT
    },
    Rule {
        name: "XPU_TP",
        scope: Scope::Xpu,
        kind: Kind::U32,
        only: &[1u64, 2u64, 4u64],
        forms: "1, 2 or 4",
        ..Rule::DEFAULT
    },
    Rule {
        name: "XPU_DUMP_H",
        scope: Scope::Xpu,
        kind: Kind::Path,
        forms: "a file path without control characters",
        ..Rule::DEFAULT
    },
    Rule {
        name: "XPU_CTX",
        scope: Scope::Xpu,
        kind: Kind::Positive,
        min: 1u64,
        max: 262144u64,
        forms: "a whole context length from 1 to 262144",
        ..Rule::DEFAULT
    },
    Rule {
        name: "XPU_MTP",
        scope: Scope::Xpu,
        kind: Kind::Flag,
        forms: "0 or 1 (0 disables MTP drafting; default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "XPU_MTP_DEPTH",
        scope: Scope::Xpu,
        kind: Kind::U32,
        min: 1u64,
        max: 15u64,
        forms: "a whole draft depth from 1 to 15 (default 6)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "XPU_MTP_CONF",
        scope: Scope::Xpu,
        kind: Kind::SignedReal,
        forms: "a finite cumulative log-probability cut (default -0.4)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "XPU_CHUNK",
        scope: Scope::Xpu,
        kind: Kind::U32,
        min: 1u64,
        max: 2048u64,
        forms: "a whole busy prompt row count from 1 to 2048 (default 64)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "XPU_CHUNK_SOLO",
        scope: Scope::Xpu,
        kind: Kind::U32,
        min: 1u64,
        max: 2048u64,
        forms: "a whole solo prompt row count from busy to 2048 (default 2048)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "XPU_VERIFY_TEST",
        scope: Scope::Xpu,
        kind: Kind::Flag,
        forms: "0 or 1 (1 runs stand-in verify checks)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "XPU_FLASHNEXT_WARM",
        scope: Scope::Xpu,
        kind: Kind::Flag,
        forms: "0 or 1 (0 skips host PLE warmup; 1 forces it)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "XPU_HOST_CACHE",
        scope: Scope::Xpu,
        kind: Kind::Flag,
        forms: "0 or 1 (1 keeps prompt-cache snapshots in host RAM, not VRAM; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "XPU_DEVICE_ID",
        scope: Scope::Xpu,
        kind: Kind::Positive,
        base: 0u8,
        forms: "a nonzero PCI device id in decimal or 0x hex",
        ..Rule::DEFAULT
    },
    Rule {
        name: "LFM3_FUSE",
        scope: Scope::Xpu,
        kind: Kind::U32,
        forms: "a whole fusion mask from 0 to 4294967295",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_SLIDE_POCKET_KEY",
        scope: Scope::Slide,
        kind: Kind::Word,
        words: &["auto", "reply", "subject", "both"],
        forms: "auto, reply, subject or both",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_SLIDE_FIT_GIB",
        scope: Scope::Slide,
        kind: Kind::Size,
        forms: "a whole nonnegative native-size GiB count",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_SLIDE_POCKET_DUMP",
        scope: Scope::Slide,
        kind: Kind::Path,
        forms: "a directory path without control characters, where each lesson's read rows are written",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_SLIDE_TAKE_OUT_CHECK",
        scope: Scope::Slide,
        kind: Kind::Flag,
        forms: "0 or 1 (1 takes every kept lesson out again to check the facts before it come back)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_SLIDE_TAP_CHECK",
        scope: Scope::Slide,
        kind: Kind::Flag,
        forms: "0 or 1 (1 checks tapped rows against a fresh run's)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_SLIDE_TRACE",
        scope: Scope::Slide,
        kind: Kind::Toggle,
        forms: "0, 1, true or false (1 logs folded-memory routes, taught text and cues)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_SLIDE_LEGACY",
        scope: Scope::Slide,
        kind: Kind::Toggle,
        forms: "0, 1, true or false (1 serves --slide with the pocket learner, not folded memory)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_SLIDE_FAST_CUES",
        scope: Scope::Slide,
        kind: Kind::Toggle,
        forms: "0, 1, true or false (1 skips the model-written concept cues of a lesson)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_SLIDE_AUTO_ALL",
        scope: Scope::Slide,
        kind: Kind::Toggle,
        forms: "0, 1, true or false (1 learns from every key's chat turns, not only admin keys')",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_SLIDE_AUTO",
        scope: Scope::Slide,
        kind: Kind::Toggle,
        forms: "0, 1, true or false (0 turns off learning from chat turns; default on)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_SLIDE_FORGET_FAIL",
        scope: Scope::Hooks,
        kind: Kind::U32,
        trim: " ",
        forms: "a whole fact index from 0 to 4294967295 (0 disables the planted failure)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_MINIMAX_GRAPHS",
        scope: Scope::MinimaxM3,
        kind: Kind::Flag,
        forms: "0 or 1 (1 records one-stream decode verify windows as CUDA graphs; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_NEMOTRON_WIDE_ROUNDS",
        scope: Scope::Nemotron,
        kind: Kind::Flag,
        forms: "0 or 1 (default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_ENGRAM",
        scope: Scope::Metal,
        kind: Kind::Word,
        words: &["nvme", "ram", "gpu"],
        forms: "nvme, ram or gpu (where Hy4-flash's Engram tables live; default nvme)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_HY4_DRAFT_BITS",
        scope: Scope::Metal,
        kind: Kind::U32,
        only: &[4u64, 8u64, 16u64],
        forms: "4, 8 or 16 (Hy4-flash's DFly2 linears quantized at load; default 16, BF16)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "HF_TOKEN",
        scope: Scope::Hub,
        kind: Kind::Path,
        trim: " \t\n\r\x0b\x0c",
        forms: "a Hugging Face token without control characters (pull only)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "HUGGING_FACE_HUB_TOKEN",
        scope: Scope::Hub,
        kind: Kind::Path,
        trim: " \t\n\r\x0b\x0c",
        forms: "a Hugging Face token without control characters (pull only)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "HF_TOKEN_PATH",
        scope: Scope::Hub,
        kind: Kind::Path,
        forms: "a path without control characters to the Hugging Face token file (pull only)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "FZ_BATCH_MTP_CHAIN",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        blank_default: false,
        forms: "0 or 1 (1 chains a batch's MTP drafts; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "FZ_BATCH_MTP_SERIAL",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        blank_default: false,
        forms: "0 or 1 (1 gives each stream its own draft buffers; default 0)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "FZ_VERIFY_OVERLAP",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        blank_default: false,
        forms: "0 or 1 (0 verifies on a serial encoder; default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "FZ_SETTLE_SYNC",
        scope: Scope::Flashnext,
        kind: Kind::Flag,
        blank_default: false,
        forms: "0 or 1 (set drops the cross-round fence; default unset)",
        ..Rule::DEFAULT
    },
];

pub static DSV41_RULES: [Rule; 93] = [
    Rule {
        name: "TF_DSV41_MHC_DEFER",
        scope: Scope::Dsv41,
        kind: Kind::Toggle,
        trim: " \t",
        no_word: false,
        forms: "0, 1, true, false, on, off or yes (any case)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_COEF_LATE",
        scope: Scope::Dsv41,
        kind: Kind::Toggle,
        trim: " \t",
        no_word: false,
        forms: "0, 1, true, false, on, off or yes (any case)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_LOOKUP",
        scope: Scope::Dsv41,
        kind: Kind::Toggle,
        trim: " \t",
        forms: "0, 1, true, false, on, off, yes or no (any case); blank turns lookup drafts off",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_LOOKUP_PLAN",
        scope: Scope::Dsv41,
        kind: Kind::Toggle,
        trim: " \t",
        forms: "0, 1, true, false, on, off, yes or no (any case)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_COPY_DRAFTER",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_GM_V3",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_OWN_PREFILL",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_DRAFTS",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_GRAPHS",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_LAYER_HASH",
        scope: Scope::Dsv41,
        kind: Kind::Path,
        forms: "an opt-in per-rank hash prefix without control characters",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_AOT_GUARD",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ENGRAM_PREFETCH",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_BIAS_VL",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1 (either selects the vision bias; unset or blank does not)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_FLOOR_PRICE",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_SESSIONS",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_SAMPLING",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_SLOT_DRAFTS",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_FORMS_INPLACE",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_EX_STACKS",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_STREAM_LAZY",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_GRAPH_LOG",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_WIN_PROF",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_BOOT_TRACE",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_PREFILL_PIECES",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_GREEDY_GPU",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_DRAFT_TIMED",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_LANE_ALLOC",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_SYNC_EACH",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ENGRAM_POLL",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ENGRAM_AIO",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ENGRAM_URING",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_KV_SPLIT",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_NEEDS_POOL",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_KV_SPLIT_DEDUP",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " \t",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_KV_SPLIT_EARLY",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " \t",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_KV_SPLIT_HISTORY",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " \t",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_PREFILL_ADAPT",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_R1",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_PREFETCH_AHEAD",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_KV_NORM_STORE",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_FLOAT_LINEAR",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ROUTER_GROUP_ROT",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_SCHEMA_PROMPT",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " \t\r\n",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_TOOL_GRAMMAR",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        alias_of: Some("TENSORFOLD_TOOL_GRAMMAR"),
        forms: "0 or 1 (ignored while TENSORFOLD_TOOL_GRAMMAR is set)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_PIECE_RUNS",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_REPLAY_RUNS",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_JOIN_DRAFTS",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_TAIL_JOIN",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_PF_WS_SHARE",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_SESSION_SKIP_COVERED",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_SESSION_DELTA",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_SESSION_SLOTS",
        scope: Scope::Dsv41,
        kind: Kind::Flag,
        trim: " ",
        forms: "0 or 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ENGRAM_QD",
        scope: Scope::Dsv41,
        kind: Kind::U32,
        forms: "a whole reader-thread count from 0 to 4294967295 (0 reads serially)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ENGRAM_READERS",
        scope: Scope::Dsv41,
        kind: Kind::U32,
        max: 32u64,
        forms: "a whole reader-thread count from 0 to 32 (0 reads serially)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_GEN_STREAMS",
        scope: Scope::Dsv41,
        kind: Kind::Size,
        min: 1u64,
        forms: "a whole request count from 1 to the native size maximum",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_CONTEXT",
        scope: Scope::Dsv41,
        kind: Kind::U64,
        min: 1u64,
        max: i64::MAX as u64,
        forms: "a whole position count from 1 to 9223372036854775807",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_SLOTS",
        scope: Scope::Dsv41,
        kind: Kind::U32,
        min: 1u64,
        max: 16u64,
        forms: "a whole slot count from 1 to 16",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_NUCLEUS",
        scope: Scope::Dsv41,
        kind: Kind::U32,
        forms: "a whole candidate count from 0 to 4294967295 (0 disables the nucleus)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_POOL_TOKENS",
        scope: Scope::Dsv41,
        kind: Kind::U64,
        forms: "a whole unsigned 64-bit token count",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_KV_SPLIT_UNION_MIB",
        scope: Scope::Dsv41,
        kind: Kind::U64,
        max: ((i64::MAX as u64) >> 20),
        forms: "a whole MiB count from 0 to 8796093022207",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_PREFILL_ROWS",
        scope: Scope::Dsv41,
        kind: Kind::U64,
        trim: " ",
        forms: "a whole unsigned 64-bit row count",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_INDEX_BUDGET_MIB",
        scope: Scope::Dsv41,
        kind: Kind::U64,
        trim: " ",
        min: 1u64,
        max: 4096u64,
        forms: "a whole MiB count from 1 to 4096",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_BATCH_SHORT",
        scope: Scope::Dsv41,
        kind: Kind::U64,
        trim: " ",
        forms: "a whole unsigned 64-bit token count",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_LONG_PROMPT",
        scope: Scope::Dsv41,
        kind: Kind::U64,
        trim: " ",
        min: 1u64,
        forms: "a whole token count of at least 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_PREFILL_CONCURRENT",
        scope: Scope::Dsv41,
        kind: Kind::U64,
        trim: " ",
        forms: "a whole unsigned 64-bit prompt count",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_PREFILL_ADAPT_MIN",
        scope: Scope::Dsv41,
        kind: Kind::U64,
        trim: " ",
        min: 16u64,
        forms: "a whole row count of at least 16",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_FLOOR_HARD_GIB",
        scope: Scope::Dsv41,
        kind: Kind::PositiveReal,
        trim: " ",
        forms: "a finite GiB amount greater than 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_PF_WS_FLOOR_GIB",
        scope: Scope::Dsv41,
        kind: Kind::Real,
        forms: "a finite GiB amount of at least 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_GRAPH_FLOOR_GIB",
        scope: Scope::Dsv41,
        kind: Kind::Real,
        forms: "a finite GiB amount of at least 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_GRAPH_COST_MIB",
        scope: Scope::Dsv41,
        kind: Kind::Real,
        forms: "a finite MiB amount of at least 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_EXPERT_TOPP",
        scope: Scope::Dsv41,
        kind: Kind::SignedReal,
        forms: "a finite number",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_PREFILL_SHARE",
        scope: Scope::Dsv41,
        kind: Kind::PositiveReal,
        trim: " ",
        max: 1u64,
        forms: "a finite share greater than 0 and at most 1",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_FLOOR_GIB",
        scope: Scope::Dsv41,
        kind: Kind::PositiveReal,
        trim: " ",
        forms: "a finite GiB amount greater than 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_FLOOR_PF_CHUNK_GIB",
        scope: Scope::Dsv41,
        kind: Kind::Real,
        trim: " ",
        forms: "a finite GiB amount of at least 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_FLOOR_PF_INDEX_GIB",
        scope: Scope::Dsv41,
        kind: Kind::Real,
        trim: " ",
        forms: "a finite GiB amount of at least 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_FLOOR_PF_HOST_GIB",
        scope: Scope::Dsv41,
        kind: Kind::Real,
        trim: " ",
        forms: "a finite GiB amount of at least 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_FLOOR_PF_OTHER_GIB",
        scope: Scope::Dsv41,
        kind: Kind::Real,
        trim: " ",
        forms: "a finite GiB amount of at least 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ADMIT_FREE_FLOOR_GIB",
        scope: Scope::Dsv41,
        kind: Kind::Real,
        trim: " ",
        forms: "a finite GiB amount of at least 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_FLOOR_REFUSE_S",
        scope: Scope::Dsv41,
        kind: Kind::Real,
        trim: " ",
        forms: "a finite number of seconds of at least 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ADMIT_CACHE_KEEP_GB",
        scope: Scope::Dsv41,
        kind: Kind::Real,
        trim: " ",
        forms: "a finite GiB amount of at least 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_PREFILL_ADAPT_GIB",
        scope: Scope::Dsv41,
        kind: Kind::Real,
        trim: " ",
        forms: "a finite GiB amount of at least 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_PREFILL_ADAPT_UP_GIB",
        scope: Scope::Dsv41,
        kind: Kind::Real,
        trim: " ",
        forms: "a finite GiB amount of at least 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_IMAGES",
        scope: Scope::Dsv41,
        kind: Kind::Word,
        trim: " ",
        words: &["0", "native"],
        forms: "native or 0",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_LAYERS",
        scope: Scope::Dsv41,
        kind: Kind::Range,
        forms: "lo-hi: two whole layer numbers from 0 to 4294967295 with lo <= hi",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ROWS_CAP",
        scope: Scope::Dsv41,
        kind: Kind::U32,
        only: &[
            1u64, 2u64, 3u64, 4u64, 5u64, 6u64, 7u64, 8u64, 12u64, 16u64, 24u64, 32u64, 48u64,
            64u64,
        ],
        forms: "1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48 or 64",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ROUND_PROF",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 logs DeepSeek-V4.1 Metal decode rounds' host and GPU milliseconds by rows)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_SMALL",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (1 reads a DeepSeek-V4.1 Metal checkpoint's config at its own small shapes)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ASSETS",
        scope: Scope::Dsv41,
        kind: Kind::Path,
        forms: "a directory path without control characters holding DeepSeek-V4.1's Engram token map",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ENGRAM_DIR",
        scope: Scope::Dsv41,
        kind: Kind::Path,
        forms: "a directory path without control characters holding DeepSeek-V4.1's packed Engram tables",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ENGRAM_VERIFY",
        scope: Scope::Metal,
        kind: Kind::Word,
        words: &["sample", "full"],
        forms: "sample or full (full also checks every byte of the Engram tables at boot)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_ENGRAM_CACHE",
        scope: Scope::Dsv41,
        kind: Kind::U32,
        forms: "a whole Engram record count a layer from 0 to 4294967295 (default 4194304)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_MARKOV_GPU",
        scope: Scope::Metal,
        kind: Kind::Flag,
        forms: "0 or 1 (0 draws DSpark drafts on the host from each row's 64 best logits; default 1)",
        ..Rule::DEFAULT
    },
    Rule {
        name: "TF_DSV41_DSPARK_BLOCK",
        scope: Scope::Metal,
        kind: Kind::U32,
        forms: "a whole DSpark block of 1 to 15 drafts, 0 for the checkpoint's (default 7)",
        ..Rule::DEFAULT
    },
];
/// The Inkling 2 Mini Metal rules (upstream returns \[22\]Rule; the port a slice).
pub fn inkling2_rules() -> &'static [Rule] {
    &[
        Rule {
            name: "TF_EXL3_DISP",
            scope: Scope::Metal,
            kind: Kind::Flag,
            forms: "0 or 1 (1 logs EXL3 dispatch and barrier totals; default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_AUTO_DRAFTER",
            scope: Scope::Metal,
            kind: Kind::Flag,
            forms: "0 or 1 (1 auto-loads a bundled Inkling 2 Mini drafter/ or dflash2/ DFlash2 sidecar when --drafter is omitted; default 1)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DF2_CHANCES",
            scope: Scope::Metal,
            kind: Kind::Flag,
            forms: "0 or 1 (1 records DFlash2 draft token probabilities; default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DF2_CONF_LOG",
            scope: Scope::Metal,
            kind: Kind::Flag,
            forms: "0 or 1 (1 logs DFlash2 confidence; default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DF2_FLOOR",
            scope: Scope::Metal,
            kind: Kind::Real,
            max: 1u64,
            forms: "a finite probability from 0 to 1 (DFlash2 verification floor; default 0.4 in fast profile)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DF2_GUMBEL_ALPHA",
            scope: Scope::Metal,
            kind: Kind::PositiveReal,
            max: 2u64,
            forms: "positive number <= 2 (Gumbel noise weight alpha for sampled Inkling 2 Mini DFlash2 drafting; default 0.85)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DF2_GUMBEL_COUPLE",
            scope: Scope::Metal,
            kind: Kind::Flag,
            forms: "0 or 1 (1 couples Inkling 2 Mini DFlash2 drafts on sampled streams to target keyed Gumbel-Max noise; default 1)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DF2_TREE",
            scope: Scope::Metal,
            kind: Kind::Flag,
            forms: "0 or 1 (1 enables fixed-budget calibrated best-first DFlash2 tree verify on Inkling 2 Mini; default 1 in fast profile, 0 in bare)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DF2_TREE_BUDGET",
            scope: Scope::Metal,
            kind: Kind::U32,
            min: 2u64,
            max: 16u64,
            forms: "integer 2..16 (total verify rows for lone Inkling 2 Mini DFlash2 tree; default 8)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DF2_TREE_SLOPE",
            scope: Scope::Metal,
            kind: Kind::PositiveReal,
            max: 4u64,
            forms: "positive number <= 4 (initial logistic calibration slope for Inkling 2 Mini DFlash2 tree; default 0.85)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DF2_VOCAB",
            scope: Scope::Metal,
            kind: Kind::Path,
            forms: "a path to a DFlash2 shortlist vocab table",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DRAFTER",
            scope: Scope::Metal,
            kind: Kind::Word,
            words: &["dspark", "dflash2"],
            forms: "dspark or dflash2 (overrides drafter type auto-detection)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DRAFT_CONF",
            scope: Scope::Metal,
            kind: Kind::Flag,
            forms: "0 or 1 (1 computes DSpark draft confidence; default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DRAFT_CONF_LOG",
            scope: Scope::Metal,
            kind: Kind::Flag,
            forms: "0 or 1 (1 logs DSpark draft confidence; default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DRAFT_FLOOR",
            scope: Scope::Metal,
            kind: Kind::Real,
            max: 1u64,
            forms: "a finite probability from 0 to 1 (DSpark verification floor)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_DRAFT_MAX_LANES",
            scope: Scope::Metal,
            kind: Kind::U32,
            forms: "a whole lane count (0 drafts at every width; default 12 in fast profile, 0 in bare)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_FAST_PROFILE",
            scope: Scope::Metal,
            kind: Kind::Flag,
            forms: "0 or 1 (1 enables the proven Inkling 2 Mini Metal fast-path defaults when unset; set 0 to use bare defaults; default 1)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_PROMPT_ROWS",
            scope: Scope::Metal,
            kind: Kind::U32,
            min: 128u64,
            max: 4096u64,
            forms: "128, 512, 1024, 2048 or 4096 (Inkling 2 Mini Metal fast-profile prompt chunk rows; default from RAM: 4096 at 32 GB or more, 512 from 20 GB, else 128)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_SHARED_DRAFTS",
            scope: Scope::Metal,
            kind: Kind::U32,
            forms: "a whole draft cap per stream in a shared round (clamped to 1..7; default 7 in fast profile, 3 in bare)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_STAGE_MS",
            scope: Scope::Metal,
            kind: Kind::Flag,
            forms: "0 or 1 (1 splits pass stages into separate command buffers for stagems logging; default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_STAGE_MS_PREFILL",
            scope: Scope::Metal,
            kind: Kind::Flag,
            forms: "0 or 1 (1 extends TF_INK_STAGE_MS per-stage GPU timing to prefill chunks past 16 rows; default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_INK_TAIL_HASH",
            scope: Scope::Metal,
            kind: Kind::Flag,
            forms: "0 or 1 (1 logs prefill tail hidden hash; default 0)",
            ..Rule::DEFAULT
        },
    ]
}

/// DeepSeek runtime settings, validated in the family scope (environment_deepseek.zig:2).
#[allow(clippy::needless_update)]
pub fn deepseek_rules() -> &'static [Rule] {
    &[
        Rule {
            name: "TF_DSV41_AOT_TRACE",
            scope: Scope::Dsv41,
            kind: Kind::Path,
            forms: "a path without control characters",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_GRAMMAR_TOKENIZER",
            scope: Scope::Dsv41,
            kind: Kind::Path,
            forms: "a path without control characters",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_ACCEPT_LOG",
            scope: Scope::Dsv41,
            kind: Kind::Path,
            forms: "a path without control characters",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PHASES_OUT",
            scope: Scope::Dsv41,
            kind: Kind::Path,
            forms: "a path without control characters",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PREPARED",
            scope: Scope::Dsv41,
            kind: Kind::Path,
            forms: "a path without control characters",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PROFILE",
            scope: Scope::Dsv41,
            kind: Kind::Path,
            forms: "a path without control characters",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_TRACE_TOKENS",
            scope: Scope::Dsv41,
            kind: Kind::Path,
            forms: "a path without control characters",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_CALIB_DIR",
            scope: Scope::Dsv41,
            kind: Kind::Path,
            forms: "a directory path without control characters holding stored cost tables",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_CALIB_FILE",
            scope: Scope::Dsv41,
            kind: Kind::Path,
            forms: "a path without control characters to one stored cost table",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_SESSION_DISK",
            scope: Scope::Dsv41,
            kind: Kind::Path,
            trim: " ",
            forms: "a path without control characters",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PF_DENSE_TABLE",
            scope: Scope::Dsv41,
            kind: Kind::Path,
            forms: "a path without control characters",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_TP_KERNEL_IMAGE",
            scope: Scope::Dsv41,
            kind: Kind::Path,
            forms: "a transport kernel image path without control characters",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_BRANCHES",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["0", "off", "serial", "e4", "1", "on", "streams"],
            word_values: &[0u64, 0u64, 0u64, 0u64, 1u64, 1u64, 1u64],
            fold: true,
            trim: " \t",
            forms: "0 or off or serial or e4 or 1 or on or streams",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_BRANCHES_ROWS",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            min: 1u64,
            max: 4096u64,
            trim: " \t",
            forms: "a whole count 1..4096 (default 64)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_BRANCHES_PRIO",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["main", "side", "equal"],
            fold: false,
            trim: " \t",
            forms: "main or side or equal",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_DRAFT_GRAPHS",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["0", "device", "1"],
            word_values: &[0u64, 2u64, 1u64],
            fold: false,
            forms: "0 (host), 1 (device candidates and CUDA graphs), or device (eager device candidates); unset or blank: host",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_DRAFT_GRAPHS_MAX",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            blank_default: false,
            forms: "a whole maximum draft graph count from 0 to 4294967295 (unset: 32)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_GRAPH_FLOOR",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["shed", "hold"],
            fold: false,
            forms: "shed or hold (unset or blank: shed)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_DRAFT_CHAIN",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            forms: "0 or 1 (1 runs the draft chain on the device; unset or blank: host chain)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_DRAFT_OVERLAP",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            forms: "0 or 1 (1 overlaps device-started ingests with the window tail; unset or blank: serial)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_DRAFT_CAPTURE",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            forms: "0 or 1 (1 captures each new draft pass key; unset or blank: no captures)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_SAMP_BATCH",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            forms: "0 or 1 (1 batches keyed sampling segments; unset or blank: 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_DRAFT_BATCH_PROJ",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["0", "1", "check"],
            fold: false,
            forms: "0 (per slot), 1 (one batched projection), or check (batched plus per-slot comparison); unset or blank: 0",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_SLOT_DRAFT_GROUP",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            min: 1u64,
            blank_default: false,
            forms: "a positive whole slot group no larger than the runtime group maximum (unset: that maximum)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_ENGRAM_GATE",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " \t",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_ENGRAM_GATE_ROWS",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            min: 1u64,
            trim: " \t",
            forms: "a whole count 1..4294967295 (default 128)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_ENGRAM_GATE_TIMEOUT_S",
            scope: Scope::Dsv41,
            kind: Kind::Real,
            max: 9223372036u64,
            trim: " \t",
            forms: "a finite number from 0 to 9223372036 (default 30)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_ENGRAM_WAIT_S",
            scope: Scope::Dsv41,
            kind: Kind::Real,
            max: 18446744073u64,
            trim: " \t",
            forms: "a finite number from 0 to 18446744073 (default 300)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_GRAPHS_MAX",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            max: 2147483647u64,
            blank_default: false,
            forms: "a whole graph-cache maximum from 0 to 2147483647 (unset: 48)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_GRAPH_BUCKET",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            min: 1u64,
            trim: " \t\r\n",
            forms: "a whole count 1..4294967295 (default 2048)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_GRAPH_BUCKET_GROW",
            scope: Scope::Dsv41,
            kind: Kind::PositiveReal,
            min: 1u64,
            max: 16u64,
            blank_default: false,
            forms: "a finite graph bucket growth factor from 1 to 16 (unset: 1.25)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_GRAPH_ROWS_MAX",
            scope: Scope::Dsv41,
            kind: Kind::U64,
            trim: " \t\r\n",
            forms: "a whole count 0..18446744073709551615 (default 64)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_LIN2",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["0", "off", "1", "on", "lanes", "linear"],
            word_values: &[0u64, 0u64, 1u64, 1u64, 2u64, 3u64],
            fold: true,
            trim: " \t\r\n",
            forms: "0 or off or 1 or on or lanes or linear",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_LIN2_PF",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " \t\r\n",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_LIN2_CLUSTER",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " \t\r\n",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_LIN2_WK",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            only: &[4u64, 8u64],
            trim: " \t\r\n",
            forms: "a whole count 4 / 8 (default both)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_L2PF",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["0", "off", "none", "false", "1", "on", "true", "bulk"],
            word_values: &[0u64, 0u64, 0u64, 0u64, 1u64, 1u64, 1u64, 1u64],
            fold: true,
            trim: " \t",
            forms: "0 or off or none or false or 1 or on or true or bulk",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_L2PF_ROWS",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            trim: " \t",
            forms: "a whole count 0..4294967295 (default 16)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_L2PF_MB",
            scope: Scope::Dsv41,
            kind: Kind::SignedReal,
            trim: " \t",
            forms: "any finite number (default emitter value)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_L2PF_CHUNK_KB",
            scope: Scope::Dsv41,
            kind: Kind::SignedReal,
            trim: " \t",
            forms: "any finite number (default emitter value)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_L2PF_PACE_GBPS",
            scope: Scope::Dsv41,
            kind: Kind::SignedReal,
            trim: " \t",
            forms: "any finite number (default emitter value)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_L2PF_PACE_CTAS",
            scope: Scope::Dsv41,
            kind: Kind::SignedReal,
            trim: " \t",
            forms: "any finite number (default emitter value)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_L2PF_DELAY_US",
            scope: Scope::Dsv41,
            kind: Kind::SignedReal,
            trim: " \t",
            forms: "any finite number (default emitter value)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_L2PF_SITES",
            scope: Scope::Dsv41,
            kind: Kind::WordSet,
            words: &["x", "o", "f"],
            fold: true,
            split: ",",
            items: 3usize,
            trim: " \t",
            forms: "comma-separated x, o or f, three entries",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_L2PF_PACE_SITES",
            scope: Scope::Dsv41,
            kind: Kind::WordSet,
            words: &["x", "f"],
            fold: true,
            split: ",",
            items: 2usize,
            trim: " \t",
            forms: "comma-separated x or f, two entries",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_L2PF_AT",
            scope: Scope::Dsv41,
            kind: Kind::WordSet,
            words: &["before"],
            fold: true,
            split: ",",
            items: 1usize,
            trim: " \t",
            forms: "one comma-separated before entry (any case)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PROMPT_PROF",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PHASES",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["0", "1", "sync"],
            fold: false,
            forms: "0 (off), 1 (wall phases), or sync (synchronized phases); unset or blank: off",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PREPARED_WRITE",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PREPARED_VERIFY",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_ROUND_GRAPH",
            scope: Scope::Dsv41,
            kind: Kind::WordSet,
            words: &["split", "gate"],
            set_switch: true,
            split: ", ",
            trim: " \t",
            forms: "0, 1 or split and gate separated by comma or space",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_ROUND_GRAPH_HEAD",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            min: 1u64,
            trim: " \t",
            forms: "a whole count 1..4294967295 (default existing head)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_SAMP_STATS",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["split", "row"],
            fold: false,
            forms: "split (statistics over every SM) or row (one CTA a row); unset or blank: split",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PIECES_FLOOR",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_SESSION_DISK_MIN",
            scope: Scope::Dsv41,
            kind: Kind::U64,
            empty_default_only: true,
            forms: "a whole count 0..18446744073709551615 (default existing minimum)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_SESSION_RESIDENT",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            blank_default: false,
            forms: "a whole idle-chat residency count from 0 to 4294967295 (unset: unlimited; 0: none idle)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_SESSION_RAM_MIB",
            scope: Scope::Dsv41,
            kind: Kind::U64,
            empty_default_only: true,
            forms: "a whole count 0..18446744073709551615 (default existing budget)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_SESSION_STAGING_MIB",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            blank_default: false,
            forms: "a whole session staging MiB count from 0 to 4294967295 (unset: 128)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_SESSION_DISK_GIB",
            scope: Scope::Dsv41,
            kind: Kind::Real,
            max: 17179869183u64,
            empty_default_only: true,
            forms: "a finite number from 0 to 17179869183 (default existing budget)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_SESSION_RESIDENT_GIB",
            scope: Scope::Dsv41,
            kind: Kind::Real,
            max: 17179869183u64,
            blank_default: false,
            forms: "a finite nonnegative idle-resident byte budget in GiB (unset: unlimited; 0: none idle)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_ENGRAM_WARM",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_STALL_EXIT_S",
            scope: Scope::Dsv41,
            kind: Kind::U64,
            max: 18446744073u64,
            blank_default: false,
            forms: "whole watchdog seconds from 0 to 18446744073 (unset: no stall watchdog)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_GM_GU2",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PF_4K",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PF_4K_MEMORY_OK",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PF_OVERLAP_SITE",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PF_TBO",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_INDEX_BOUND",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_X3LD_EPI",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PF_DENSE",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["off", "0", "no", "false", "fused"],
            word_values: &[0u64, 0u64, 0u64, 0u64, 1u64],
            fold: true,
            trim: " ",
            forms: "off or 0 or no or false or fused",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_GM_V2",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["0", "1", "split"],
            fold: false,
            trim: " \t",
            forms: "0 or 1 or split",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PF_DENSE_CFG",
            scope: Scope::Dsv41,
            kind: Kind::Pair,
            max: 7u64,
            trim: " ",
            pair_default: 8u32,
            forms: "configuration id 0-7, optionally followed by group 1-1024 (default 8)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PF_OVERLAP",
            scope: Scope::Dsv41,
            kind: Kind::U64,
            max: 8u64,
            trim: " ",
            forms: "a whole count 0..8 (default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_MHC_SITE_ROWS",
            scope: Scope::Dsv41,
            kind: Kind::U64,
            min: 256u64,
            max: 4096u64,
            step: 16u64,
            zero_ok: true,
            trim: " ",
            forms: "a whole count 0 or 256..4096, a multiple of 16 (default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PF_TBO_GM_SMS",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            min: 8u64,
            max: 48u64,
            zero_ok: true,
            trim: " ",
            forms: "a whole count 0 or 8..48 (default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_STREAM_RB",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            only: &[0u64, 1u64, 2u64, 4u64],
            trim: " ",
            forms: "a whole count 0 / 1 / 2 / 4 (default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_MHC_PFDEC",
            scope: Scope::Dsv41,
            kind: Kind::U64,
            max: 64u64,
            trim: " \t",
            forms: "a whole count 0..64 (default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PREFILL",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["full", "replay"],
            fold: false,
            trim: " ",
            forms: "full or replay",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PROMPT_TAIL",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["verify", "prefill"],
            fold: false,
            trim: " ",
            forms: "verify or prefill",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_MHC_DEFER_AT",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["0", "off", "exchange"],
            word_values: &[0u64, 0u64, 1u64],
            fold: true,
            trim: " \t\r\n",
            forms: "0 or off or exchange",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_MHC_DEFER_AT_ROWS",
            scope: Scope::Dsv41,
            kind: Kind::U64,
            max: 64u64,
            trim: " \t\r\n",
            forms: "a whole count 0..64 (default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_ATTN_SPLIT",
            scope: Scope::Dsv41,
            kind: Kind::U64,
            trim: " ",
            forms: "a whole count 0..18446744073709551615 (default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_ATTN_ROPE",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_MHC_TAIL",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_MOE_BF16",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PRUNE_KIT",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_RG_PRUNE",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_RMS_FOLD",
            scope: Scope::Dsv41,
            kind: Kind::Flag,
            trim: " ",
            forms: "0 or 1",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_CALIB",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            trim: " \t\r\n",
            ignore_case: true,
            words: &["cached", "default", "real", "measure", "zig"],
            forms: "cached, default, real, measure or zig, in any case (unset or blank: default on Metal)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_CALIB_SHAPE",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            trim: " \t\r\n",
            ignore_case: true,
            words: &["raw", "fit"],
            forms: "raw or fit, in any case (naming it times every row 1 to 16)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_CALIB_STAT",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            trim: " \t\r\n",
            ignore_case: true,
            words: &["median", "min"],
            forms: "median or min, in any case",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_CALIB_REPS",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            trim: " \t\r\n",
            min: 1u64,
            max: 50u64,
            forms: "a whole number of timed runs from 1 to 50",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_CALIB_WARM",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            trim: " \t\r\n",
            max: 20u64,
            forms: "a whole number of untimed runs from 0 to 20",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_CALIB_RECHECK",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            trim: " \t\r\n",
            max: 8u64,
            forms: "a whole row count from 0 to 8",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_CALIB_CYCLE",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            trim: " \t\r\n",
            max: 8u64,
            forms: "a whole row count from 0 to 8",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_CALIB_DEEP_REPS",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            trim: " \t\r\n",
            min: 1u64,
            max: 50u64,
            forms: "a whole number of timed runs from 1 to 50",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_CODE_ACCEPT",
            scope: Scope::Dsv41,
            kind: Kind::Toggle,
            trim: " \t\r\n",
            no_word: false,
            yes_word: false,
            forms: "0, 1, on, off, true or false (any case)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_DRAFT_SKIP",
            scope: Scope::Dsv41,
            kind: Kind::Toggle,
            trim: " \t\r\n",
            no_word: false,
            yes_word: false,
            forms: "0, 1, on, off, true or false (any case)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_SPEC_DRAFT",
            scope: Scope::Dsv41,
            kind: Kind::Toggle,
            trim: " \t\r\n",
            no_word: false,
            yes_word: false,
            forms: "0, 1, on, off, true or false (any case)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_SPEC_NUCLEUS",
            scope: Scope::Dsv41,
            kind: Kind::Toggle,
            trim: " \t\r\n",
            no_word: false,
            yes_word: false,
            forms: "0, 1, on, off, true or false (any case)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_DEPTH",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["cost", "static"],
            fold: true,
            trim: " \t\r\n",
            forms: "cost or static",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_DRAFT_DEPTH",
            scope: Scope::Dsv41,
            kind: Kind::Size,
            max: 15u64,
            trim: " \t\r\n",
            forms: "a whole count 0..15 (default 5 cost / 3 static)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_DEPTH_JOINT",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["0", "off", "false", "1", "on", "true", "2"],
            word_values: &[0u64, 0u64, 0u64, 1u64, 1u64, 1u64, 2u64],
            fold: true,
            trim: " \t\r\n",
            forms: "0 or off or false or 1 or on or true or 2",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_DEPTH_FAIR",
            scope: Scope::Dsv41,
            kind: Kind::Real,
            max: 4u64,
            trim: " \t\r\n",
            forms: "a finite number from 0 to 4 (default existing fair term)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_DEPTH_HOST_MS",
            scope: Scope::Dsv41,
            kind: Kind::Real,
            max: 100u64,
            trim: " \t\r\n",
            forms: "a finite number from 0 to 100 (default existing host term)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_DRAFT_PLAIN_STREAMS",
            scope: Scope::Dsv41,
            kind: Kind::Size,
            max: 16u64,
            trim: " \t\r\n",
            forms: "a whole count 0..16 (default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_LOOKUP_MIN",
            scope: Scope::Dsv41,
            kind: Kind::U64,
            min: 1u64,
            max: 64u64,
            trim: " ",
            empty_default_only: true,
            forms: "a whole count 1..64 (default 4)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_MAX_ROWS",
            scope: Scope::Dsv41,
            kind: Kind::U64,
            min: 2u64,
            max: 16u64,
            trim: " ",
            empty_default_only: true,
            forms: "a whole count 2..16 (default 16)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_TREE",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            only: &[0u64, 2u64, 3u64, 4u64],
            trim: " \t",
            forms: "a whole count 0 / 2 / 3 / 4 (default 0)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_TREE_DUP_MS",
            scope: Scope::Dsv41,
            kind: Kind::Real,
            trim: " \t",
            forms: "a finite number from 0 (default 0.4)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_TREE_ROWS",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            min: 1u64,
            max: 15u64,
            trim: " \t",
            forms: "a whole count 1..15 (default 4)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_TREE_PC",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["0", "off", "false"],
            word_values: &[0u64, 0u64, 0u64],
            fold: false,
            trim: " \t",
            forms: "0 or off or false",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_POST_BOOT_GIB",
            scope: Scope::Dsv41,
            kind: Kind::Real,
            trim: " \t\r\n",
            forms: "a finite number from 0 (default existing budget)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_BOOT_GROWTH_GIB",
            scope: Scope::Dsv41,
            kind: Kind::Real,
            trim: " \t\r\n",
            forms: "a finite number from 0 (default existing budget)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_SERVE_DIP_GIB",
            scope: Scope::Dsv41,
            kind: Kind::Real,
            trim: " \t\r\n",
            forms: "a finite number from 0 (default existing budget)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_BOOT_MEASURED",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["auto", "1", "on", "yes", "true", "0", "off", "no", "false"],
            word_values: &[0u64, 1u64, 1u64, 1u64, 1u64, 2u64, 2u64, 2u64, 2u64],
            fold: true,
            trim: " \t\r\n",
            word_fallback: Some(0u64),
            forms: "auto or 1 or on or yes or true or 0 or off or no or false",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_KV_SPLIT_COMPACT",
            scope: Scope::Dsv41,
            kind: Kind::Word,
            words: &["0", "off", "no", "false", "1", "on", "yes", "true", "force"],
            word_values: &[0u64, 0u64, 0u64, 0u64, 1u64, 1u64, 1u64, 1u64, 2u64],
            fold: true,
            trim: " \t",
            forms: "0 or off or no or false or 1 or on or yes or true or force",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_PREFILL_CHUNK",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            min: 32u64,
            max: 4096u64,
            step: 16u64,
            trim: " ",
            forms: "a whole count 32..4096, a multiple of 16 (default automatic)",
            ..Rule::DEFAULT
        },
        Rule {
            name: "TF_DSV41_CALIB_BUDGET_MS",
            scope: Scope::Dsv41,
            kind: Kind::U32,
            trim: " \t\r\n",
            max: 600000u64,
            forms: "whole milliseconds from 0 to 600000 (0: no limit)",
            ..Rule::DEFAULT
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> impl Iterator<Item = &'static Rule> {
        STOCK_RULES
            .iter()
            .chain(&SAFE_RULES)
            .chain(&DSV41_RULES)
            .chain(inkling2_rules())
    }

    /// Every reviewed rule is named once and carries its help text, and the
    /// table is the four sources' whole (environment.zig:303 rules).
    #[test]
    fn every_rule_is_unique_and_described() {
        let mut names = std::collections::HashSet::new();
        for r in all() {
            assert!(!r.name.is_empty());
            assert!(names.insert(r.name), "{} is listed twice", r.name);
            assert!(!r.forms.is_empty(), "{} has no forms text", r.name);
        }
        assert_eq!(
            names.len(),
            STOCK_RULES.len() + SAFE_RULES.len() + DSV41_RULES.len() + inkling2_rules().len()
        );
        assert!(names.len() > 400);
        // the alias retirement release is the record's
        assert_eq!(ALIAS_RETIRE, "1.4.0");
    }
}
