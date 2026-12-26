//! The looped adapter's device weights and the workspace the extra passes
//! keep. Mirrors `zig/src/families/qwen3_5/looped_memory_test.zig` (9 tests).

use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use tensorfold_qwen35::looped_config::{self as looped, Adapter};
use tensorfold_qwen35::looped_dims::{self as dims, Dims};
use tensorfold_qwen35::looped_memory as memory;

const BASE_CONFIG: &[u8] = include_bytes!("fixtures/looped_base_config.json");

const SIDECAR: &str = concat!(
    "{\"version\":2,\"loop_config\":{\"core_start\":24,\"core_end\":40,\"num_passes\":4,\"mode\":\"gated_workspace\",",
    " \"mixer_rank\":128,\"entry_rank\":128,\"lora_rank\":16,\"lora_alpha\":32.0,\"lora_targets\":\"routing_and_out\",",
    " \"coda_lora_rank\":16,\"coda_lora_layers\":12,\"per_pass_conditioning\":true,\"fp32_lora_eval\":false,",
    " \"enable_dflash_bridges\":false,\"deep_supervision\":true,\"grad_checkpoint\":true,\"max_passes\":8},",
    " \"step\":200,\"T_max\":4}"
);

fn adapter() -> Adapter {
    looped::Adapter {
        core_start: 24,
        core_end: 40,
        mixer_rank: 128,
        entry_rank: 128,
        lora_rank: 16,
        lora_alpha: 32.0,
        coda_lora_rank: 16,
        coda_lora_layers: 12,
        t_max: 4,
    }
}

fn dims_of(text: &str) -> Result<Dims, dims::Error> {
    let value: serde_json::Value = serde_json::from_str(text).expect("json");
    dims::from_config(&value)
}

thread_local! {
    static LOGGED: RefCell<String> = const { RefCell::new(String::new()) };
}

fn capture(msg: &str) {
    LOGGED.with(|l| *l.borrow_mut() = msg.to_string());
}

fn logged() -> String {
    LOGGED.with(|l| l.borrow().clone())
}

static REPORT_LOCK: Mutex<()> = Mutex::new(());

fn with_logged<T>(f: impl FnOnce() -> T) -> (T, String) {
    let _guard = REPORT_LOCK.lock().expect("report lock");
    let sink = looped::set_report(capture);
    LOGGED.with(|l| l.borrow_mut().clear());
    let out = f();
    let msg = logged();
    looped::set_report(sink);
    (out, msg)
}

static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

/// A unique temporary directory removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> TempDir {
        let id = NEXT_DIR.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-looped-memory-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        TempDir(dir)
    }

    fn path(&self) -> &str {
        self.0.to_str().expect("utf8 path")
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        std::fs::write(self.0.join(name), bytes).expect("write fixture");
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Upstream: `looped_memory_test.zig:28`.
#[test]
fn looped_memory_the_adapters_device_bytes_match_the_published_checkpoints_shapes_at_2_3_and_4_loops() {
    let d = dims_of(std::str::from_utf8(BASE_CONFIG).unwrap()).unwrap();
    assert_eq!(167_197_696, memory::weight_bytes(adapter(), d, 2).unwrap());
    assert_eq!(187_853_824, memory::weight_bytes(adapter(), d, 3).unwrap());
    assert_eq!(208_509_952, memory::weight_bytes(adapter(), d, 4).unwrap());
}

/// Upstream: `looped_memory_test.zig:36`.
#[test]
fn looped_memory_each_extra_pass_adds_the_same_gates_and_lora_matrices() {
    let d = dims_of(std::str::from_utf8(BASE_CONFIG).unwrap()).unwrap();
    let step = memory::weight_bytes(adapter(), d, 3).unwrap()
        - memory::weight_bytes(adapter(), d, 2).unwrap();
    assert_eq!(
        step,
        memory::weight_bytes(adapter(), d, 4).unwrap()
            - memory::weight_bytes(adapter(), d, 3).unwrap()
    );
    assert!(step > 0);
    assert!(matches!(
        memory::weight_bytes(adapter(), d, 0),
        Err(memory::Error::BadLoopCount)
    ));
}

/// Upstream: `looped_memory_test.zig:43`.
#[test]
fn looped_memory_the_widths_come_from_the_bases_config_not_a_constant() {
    let base = std::str::from_utf8(BASE_CONFIG).unwrap();
    let narrow = base.replace("\"hidden_size\": 5120", "\"hidden_size\": 4096");
    assert_ne!(narrow, base);
    let d = dims_of(base).unwrap();
    let n = dims_of(&narrow).unwrap();
    assert!(
        memory::weight_bytes(adapter(), n, 2).unwrap()
            < memory::weight_bytes(adapter(), d, 2).unwrap()
    );
    assert!(
        memory::workspace_bytes(adapter(), n, 8).unwrap()
            < memory::workspace_bytes(adapter(), d, 8).unwrap()
    );
}

/// Upstream: `looped_memory_test.zig:52`.
#[test]
fn looped_memory_workspace_grows_by_row() {
    let d = dims_of(std::str::from_utf8(BASE_CONFIG).unwrap()).unwrap();
    assert_eq!(2 * 10240 + 512 + 256, memory::workspace_bytes(adapter(), d, 1).unwrap());
    assert!(
        memory::workspace_bytes(adapter(), d, 64).unwrap()
            > 63 * memory::workspace_bytes(adapter(), d, 1).unwrap() / 2
    );
}

/// Upstream: `looped_memory_test.zig:61`.
#[test]
fn looped_memory_a_width_whose_bytes_overflow_is_refused_not_trapped() {
    let mut d = dims_of(std::str::from_utf8(BASE_CONFIG).unwrap()).unwrap();
    d.hidden = usize::MAX / 4;
    let (w, msg) = with_logged(|| memory::weight_bytes(adapter(), d, 2));
    assert!(matches!(w, Err(memory::Error::BadBaseConfig)));
    assert!(!msg.is_empty());
    let (s, msg) = with_logged(|| memory::workspace_bytes(adapter(), d, 8192));
    assert!(matches!(s, Err(memory::Error::BadBaseConfig)));
    assert!(!msg.is_empty());
}

/// Upstream: `looped_memory_test.zig:73`.
#[test]
fn looped_memory_nothing_is_added_without_the_adapter_without_loops_or_with_one_loop() {
    assert_eq!(0, memory::extra_bytes("d", Some(4), None, 64).unwrap());
    assert_eq!(0, memory::extra_bytes("d", None, Some("x.safetensors"), 64).unwrap());
    assert_eq!(0, memory::extra_bytes("d", Some(1), Some("x.safetensors"), 64).unwrap());
}

/// Upstream: `looped_memory_test.zig:79`.
#[test]
fn looped_memory_the_preflight_reads_the_adapters_sidecar_and_the_bases_config_json_from_their_files() {
    let tmp = TempDir::new();
    tmp.write("config.json", BASE_CONFIG);
    tmp.write("ckpt_200.json", SIDECAR.as_bytes());
    let dir = tmp.path();
    let path = tmp.0.join("ckpt_200.safetensors");
    let path = path.to_str().unwrap();
    let d = dims_of(std::str::from_utf8(BASE_CONFIG).unwrap()).unwrap();
    for n in [2u32, 3, 4] {
        let want = memory::weight_bytes(adapter(), d, n as usize).unwrap()
            + memory::workspace_bytes(adapter(), d, 64).unwrap();
        assert_eq!(
            want as u64,
            memory::extra_bytes(dir, Some(n), Some(path), 64).unwrap()
        );
    }
    assert!(matches!(
        memory::extra_bytes(dir, Some(2), Some("ckpt_200.bin"), 64),
        Err(memory::Error::BadAdapterPath)
    ));
    // a name whose stem ends in letters of ".safetensors" keeps them: its sidecar is "a_sets.json", not "a_.json"
    tmp.write("a_sets.json", SIDECAR.as_bytes());
    let odd = tmp.0.join("a_sets.safetensors");
    let odd = odd.to_str().unwrap();
    assert_eq!(
        memory::extra_bytes(dir, Some(2), Some(path), 64).unwrap(),
        memory::extra_bytes(dir, Some(2), Some(odd), 64).unwrap()
    );
    let missing = tmp.0.join("missing").join("ckpt_200.safetensors");
    let missing = missing.to_str().unwrap();
    match memory::extra_bytes(dir, Some(2), Some(missing), 64) {
        Err(memory::Error::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::NotFound),
        other => panic!("expected NotFound, got {other:?}"),
    }
    let (r, _msg) = with_logged(|| memory::extra_bytes(dir, Some(5), Some(path), 64));
    assert!(matches!(r, Err(memory::Error::BadLoopCount)));
}

// Ranks of one, no coda layers, two passes; every base width and head count
// is one except hidden_size.
const TINY_SIDECAR: &str = concat!(
    "{\"version\":2,\"loop_config\":{\"core_start\":24,\"core_end\":40,\"num_passes\":2,\"mode\":\"gated_workspace\",",
    " \"mixer_rank\":1,\"entry_rank\":1,\"lora_rank\":1,\"lora_alpha\":2.0,\"lora_targets\":\"routing_and_out\",",
    " \"coda_lora_rank\":1,\"coda_lora_layers\":0,\"per_pass_conditioning\":true,\"fp32_lora_eval\":false,",
    " \"enable_dflash_bridges\":false,\"deep_supervision\":true,\"grad_checkpoint\":true,\"max_passes\":2},",
    " \"step\":1,\"T_max\":2}"
);

fn tiny_config(hidden: u64) -> String {
    format!(
        concat!(
            "{{\"text_config\":{{\"num_hidden_layers\":64,\"head_dim\":1,\"num_attention_heads\":1,",
            "\"num_key_value_heads\":1,\n \"linear_num_key_heads\":1,\"linear_num_value_heads\":1,",
            "\"linear_key_head_dim\":1,\"linear_value_head_dim\":1,\n",
            " \"hidden_size\":{hidden},\"intermediate_size\":1}}}}"
        ),
        hidden = hidden
    )
}

fn tiny_adapter() -> Adapter {
    let value: serde_json::Value = serde_json::from_str(TINY_SIDECAR).expect("json");
    looped::parse_adapter(&value).expect("tiny adapter")
}

/// `extra_bytes` for the tiny sidecar over a base of `hidden`, at two loops
/// and `rows` rows.
fn tiny_extra(hidden: u64, rows: usize) -> Result<u64, memory::Error> {
    let tmp = TempDir::new();
    tmp.write("config.json", tiny_config(hidden).as_bytes());
    tmp.write("a.json", TINY_SIDECAR.as_bytes());
    let dir = tmp.path().to_string();
    let path = tmp.0.join("a.safetensors");
    let path = path.to_str().unwrap().to_string();
    memory::extra_bytes(&dir, Some(2), Some(&path), rows)
}

/// Upstream: `looped_memory_test.zig:140`.
#[test]
fn looped_memory_weights_and_workspace_that_each_fit_but_whose_sum_does_not_are_refused_not_trapped() {
    if usize::BITS != 64 {
        return;
    }
    let hidden: u64 = 562_949_953_421_310; // 2^49 - 2: the workspace alone is 2^64 - 16384 bytes at 8192 rows
    let d = dims_of(&tiny_config(hidden)).unwrap();
    let a = tiny_adapter();
    assert_eq!(
        usize::MAX - 16383,
        memory::workspace_bytes(a, d, 8192).unwrap()
    );
    assert!(memory::weight_bytes(a, d, 2).unwrap() > 16383);
    let (r, msg) = with_logged(|| tiny_extra(hidden, 8192));
    assert!(matches!(r, Err(memory::Error::BadBaseConfig)));
    assert!(!msg.is_empty());
}

/// Upstream: `looped_memory_test.zig:156`.
#[test]
fn looped_memory_a_sum_that_fits_keeps_its_exact_value() {
    let d = dims_of(&tiny_config(4096)).unwrap();
    let a = tiny_adapter();
    let want = memory::weight_bytes(a, d, 2).unwrap()
        + memory::workspace_bytes(a, d, 8192).unwrap();
    assert_eq!(want as u64, tiny_extra(4096, 8192).unwrap());
    // 2,236,416 weight bytes (16 core layers of 132,608 and 114,688 shared) plus 134,266,880 workspace bytes
    assert_eq!(136_503_296, tiny_extra(4096, 8192).unwrap());
}
