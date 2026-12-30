//! GLM-OCR device-free host tests mirroring `zig/src/families/glm_ocr/{host_test,ocr_test}.zig`
//! and the host walks of `hip_{engine,input,native,ops,snapshot,text,vision,weights}.zig`.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};
use tensorfold_core::picture::Rgb;
use tensorfold_glm_ocr::checkpoint::{self, Checkpoint};
use tensorfold_glm_ocr::config::{self, Error as ConfigError};
use tensorfold_glm_ocr::hip_bounds::{self, Cache, Error as BoundsError, Phase, Segment, Stream};
use tensorfold_glm_ocr::hip_plan::{self, Error as PlanError, Layout, OpenRequest};
use tensorfold_glm_ocr::ocr;
use tensorfold_glm_ocr::positions::{self, Error as PosError};
use tensorfold_glm_ocr::processor::{self, Error as ProcError, Geometry, Prepared};
use tensorfold_glm_ocr::schema::{self, Error as SchemaError};
use tensorfold_safetensors::dtype::DType;

const VALID: &str = include_str!("../fixtures/config.json");
const PREPROCESSOR: &str = include_str!("../fixtures/preprocessor_config.json");
const PROCESSOR: &str = include_str!("../fixtures/processor.json");
const TEXT_JSON: &str = include_str!("../fixtures/ocr-text.json");
const TABLE_JSON: &str = include_str!("../fixtures/ocr-table.json");

fn replace(text: &str, old: &str, new: &str) -> String {
    let at = text.find(old).expect("MissingTestField");
    format!("{}{}{}", &text[..at], new, &text[at + old.len()..])
}

// ===== host_test.zig =====

#[test]
fn glm_ocr_rejects_incompatible_decoder_rotary_tower_and_quantization_metadata() {
    config::validate(VALID).unwrap();
    for (from, to) in [
        ("\"glm_ocr\"", "\"glm4v\""),
        ("\"head_dim\": 128", "\"head_dim\": 96"),
        ("\"hidden_size\": 1536", "\"hidden_size\": 2048"),
        ("\"silu\"", "\"gelu\""),
        ("\"attention_bias\": false", "\"attention_bias\": true"),
        (
            "\"num_nextn_predict_layers\": 1",
            "\"num_nextn_predict_layers\": 0",
        ),
        (
            "\"partial_rotary_factor\": 1.0",
            "\"partial_rotary_factor\": 0.5",
        ),
        ("\"rope_type\": \"axial\"", "\"rope_type\": \"default\""),
        ("\"spatial_merge_size\": 2", "\"spatial_merge_size\": 4"),
        ("\"in_channels\": 3", "\"in_channels\": 1"),
        (
            "\"model_type\": \"glm_ocr\"",
            "\"model_type\": \"glm_ocr\", \"quantization_config\": {}",
        ),
        ("59253", "59254"),
    ] {
        let bad = replace(VALID, from, to);
        assert_eq!(
            config::validate(&bad),
            Err(ConfigError::UnsupportedGlmOcrConfig),
            "{from} -> {to}"
        );
    }
    assert_eq!(config::validate("[]"), Err(ConfigError::BadGlmOcrConfig));
}

#[test]
fn glm_ocr_admits_legacy_vision_defaults_without_changing_the_graph() {
    let mut doc: Value = serde_json::from_str(VALID).unwrap();
    let vision = doc
        .get_mut("vision_config")
        .unwrap()
        .as_object_mut()
        .unwrap();
    for key in ["in_channels", "attention_dropout", "rope_parameters"] {
        assert!(vision.remove(key).is_some());
    }
    let legacy = serde_json::to_string(&doc).unwrap();
    config::validate(&legacy).unwrap();
}

#[test]
fn glm_ocr_refuses_processor_arithmetic_changes() {
    config::validate_processor(PREPROCESSOR).unwrap();
    for (from, to) in [
        ("\"patch_size\": 14", "\"patch_size\": 16"),
        ("\"temporal_patch_size\": 2", "\"temporal_patch_size\": 1"),
        ("\"do_rescale\": true", "\"do_rescale\": false"),
        ("9633792", "10000000"),
        ("0.48145466", "0.5"),
        ("\"merge_size\": 2", "\"merge_size\": 2,\"resample\":2"),
    ] {
        let bad = replace(PREPROCESSOR, from, to);
        assert_eq!(
            config::validate_processor(&bad),
            Err(ConfigError::UnsupportedGlmOcrConfig),
            "{from} -> {to}"
        );
    }
}

#[test]
fn glm_ocr_validates_every_tensor_including_biased_patch_projections_and_mtp() {
    let mut names = schema::fixture();
    assert_eq!(names.len(), 526);
    schema::validate(&names).unwrap();
    for name in [
        "model.visual.downsample.weight",
        "model.language_model.layers.16.eh_proj.weight",
        "model.language_model.layers.0.self_attn.o_proj.weight",
    ] {
        let original = names.get(name).unwrap().clone();
        names.get_mut(name).unwrap().shape[1] += 1;
        assert_eq!(
            schema::validate(&names),
            Err(SchemaError::BadGlmOcrTensor),
            "{name}"
        );
        let slot = names.get_mut(name).unwrap();
        *slot = original.clone();
        slot.dtype = DType::F16;
        assert_eq!(
            schema::validate(&names),
            Err(SchemaError::BadGlmOcrTensor),
            "{name}"
        );
        *names.get_mut(name).unwrap() = original;
    }
    names.insert(
        "unused.weight".into(),
        schema::Entry {
            dtype: DType::BF16,
            shape: vec![1],
        },
    );
    assert_eq!(
        schema::validate(&names),
        Err(SchemaError::UnexpectedGlmOcrTensor)
    );
    names.remove("unused.weight");
    names.remove("model.visual.patch_embed.proj.bias");
    assert_eq!(
        schema::validate(&names),
        Err(SchemaError::MissingGlmOcrTensor)
    );
}

/// Mirrors `host_test.zig:100` "GLM-OCR opens the downloaded checkpoint read-only without a GPU".
/// Upstream skips without a downloaded model directory; `GLM_OCR_MODEL_DIR` names it.
#[test]
fn glm_ocr_opens_the_downloaded_checkpoint_readonly_without_a_gpu() {
    let Ok(dir) = std::env::var("GLM_OCR_MODEL_DIR") else {
        eprintln!("skipping: set GLM_OCR_MODEL_DIR to the downloaded GLM-OCR checkpoint");
        return;
    };
    let ck = Checkpoint::open(Path::new(&dir)).unwrap();
    assert_eq!(ck.names().len(), 526);
    let patch = ck.get("model.visual.patch_embed.proj.weight").unwrap();
    assert_eq!(patch.dtype, DType::BF16);
    assert_eq!(patch.shape, vec![1024, 3, 2, 14, 14]);
    let head = ck.get("lm_head.weight").unwrap();
    assert_eq!(head.dtype, DType::BF16);
    assert_eq!(head.shape, vec![59392, 1536]);
}

/// Port-added: `Checkpoint::open` over a synthetic header-only safetensors image,
/// built in a temp directory from the embedded config/preprocessor fixtures and
/// the 526-tensor schema (no mapped payload is read).
#[test]
fn glm_ocr_checkpoint_manifest_open_refusals_and_tensor_lookup() {
    let dir = temp_dir("checkpoint");
    write_synthetic_checkpoint(&dir);
    let ck = Checkpoint::open(&dir).unwrap();
    assert_eq!(ck.names().len(), 526);
    let patch = ck.get("model.visual.patch_embed.proj.weight").unwrap();
    assert_eq!(patch.dtype, DType::BF16);
    assert_eq!(patch.shape, vec![1024, 3, 2, 14, 14]);
    assert_eq!(
        ck.get("absent.weight").unwrap_err().name(),
        "MissingGlmOcrTensor"
    );
    assert_eq!(ck.entry("lm_head.weight").unwrap().dtype, DType::BF16);
    // incompatible config is refused before the safetensors header is read
    fs::write(
        dir.join("config.json"),
        VALID.replace("\"glm_ocr\"", "\"glm4v\""),
    )
    .unwrap();
    assert!(matches!(
        Checkpoint::open(&dir),
        Err(checkpoint::Error::Config(
            ConfigError::UnsupportedGlmOcrConfig
        ))
    ));
    // absent manifests are Io errors
    assert!(matches!(
        Checkpoint::open(Path::new("/nonexistent/glm-ocr")),
        Err(checkpoint::Error::Io)
    ));
    fs::remove_dir_all(&dir).unwrap();
}

static TEMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tensorfold-glm-ocr-{}-{tag}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Header-only safetensors image with all 526 schema tensors' offsets; the file
/// length is extended sparsely to the last byte so no payload is written.
fn write_synthetic_checkpoint(dir: &Path) {
    fs::write(dir.join("config.json"), VALID).unwrap();
    fs::write(dir.join("preprocessor_config.json"), PREPROCESSOR).unwrap();
    let fixture = schema::fixture();
    let mut header = serde_json::Map::new();
    let mut offset: u64 = 0;
    for (name, entry) in &fixture {
        let mut bytes: u64 = 2;
        for &d in &entry.shape {
            bytes *= d as u64;
        }
        let start = offset;
        let end = start + bytes;
        offset = end;
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": entry.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let text = serde_json::to_string(&Value::Object(header)).unwrap();
    let mut file_bytes = (text.len() as u64).to_le_bytes().to_vec();
    file_bytes.extend_from_slice(text.as_bytes());
    let data_start = file_bytes.len() as u64;
    let path = dir.join("model.safetensors");
    fs::write(&path, &file_bytes).unwrap();
    let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(data_start + offset).unwrap();
}

fn prepare_pixels(height: usize, width: usize) -> Vec<u8> {
    let mut pixels = vec![0u8; height * width * 3];
    for y in 0..height {
        for x in 0..width {
            for ch in 0..3 {
                pixels[(y * width + x) * 3 + ch] = (y * 17 + x * 29 + ch * 83) as u8;
            }
        }
    }
    pixels
}

#[test]
fn glm_ocr_pixels_and_merge_order_match_independent_transformers_fingerprints() {
    let doc: Value = serde_json::from_str(PROCESSOR).unwrap();
    for cell in doc["cases"].as_array().unwrap() {
        let height = cell["height"].as_u64().unwrap() as usize;
        let width = cell["width"].as_u64().unwrap() as usize;
        let grid = cell["grid"].as_array().unwrap();
        let p = processor::prepare_rgb(
            &Rgb {
                height,
                width,
                pixels: prepare_pixels(height, width),
            },
            6144,
        )
        .unwrap();
        assert_eq!(grid[1].as_u64().unwrap() as usize * 14, p.geometry.h);
        assert_eq!(grid[2].as_u64().unwrap() as usize * 14, p.geometry.w);
        assert_eq!(
            cell["tokens"].as_u64().unwrap() as usize,
            p.geometry.tokens()
        );
        let mut bytes = Vec::with_capacity(p.pixels.len() * 4);
        for v in &p.pixels {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(digest, cell["sha256"].as_str().unwrap(), "{height}x{width}");
    }
    for cell in doc["geometry"].as_array().unwrap() {
        let got = processor::geometry(
            cell["height"].as_u64().unwrap() as usize,
            cell["width"].as_u64().unwrap() as usize,
        )
        .unwrap();
        assert_eq!(
            got,
            Geometry {
                h: cell["h"].as_u64().unwrap() as usize,
                w: cell["w"].as_u64().unwrap() as usize
            }
        );
    }
}

#[test]
fn glm_ocr_image_positions_match_transformers_across_multiple_non_square_images() {
    let doc: Value = serde_json::from_str(PROCESSOR).unwrap();
    let f = &doc["positions"];
    let ids: Vec<u32> = f["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let grids: Vec<[usize; 3]> = f["grids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| {
            let a = g.as_array().unwrap();
            [
                a[0].as_u64().unwrap() as usize,
                a[1].as_u64().unwrap() as usize,
                a[2].as_u64().unwrap() as usize,
            ]
        })
        .collect();
    let expected: Vec<[i32; 3]> = f["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let a = r.as_array().unwrap();
            [
                a[0].as_i64().unwrap() as i32,
                a[1].as_i64().unwrap() as i32,
                a[2].as_i64().unwrap() as i32,
            ]
        })
        .collect();
    let images: Vec<Geometry> = grids
        .iter()
        .map(|g| Geometry {
            h: g[1] * 14,
            w: g[2] * 14,
        })
        .collect();
    let mut rows = vec![[0i32; 3]; ids.len()];
    let result = positions::fill(&ids, &images, &mut rows).unwrap();
    assert_eq!(f["delta"].as_i64().unwrap() as i32, result.delta);
    assert_eq!(rows, expected);
    assert_eq!(
        positions::fill(&ids, &images[..1], &mut rows),
        Err(PosError::BadImageSpan)
    );
    let mut corrupt = ids.clone();
    corrupt[3] = 7;
    assert_eq!(
        positions::fill(&corrupt, &images, &mut rows),
        Err(PosError::BadImageSpan)
    );
}

#[test]
fn glm_ocr_admits_the_unchanged_linked_bee_image_and_output_side_rounding() {
    let g = processor::geometry(3456, 5184).unwrap();
    assert_eq!(g, Geometry { h: 1792, w: 2688 });
    assert_eq!(g.tokens(), 6144);
    let wide = processor::geometry(41, 8192).unwrap();
    assert_eq!(wide, Geometry { h: 28, w: 8204 });
    assert_eq!(processor::geometry(8192, 8192), Err(ProcError::Oversized));
}

#[test]
fn glm_ocr_refuses_invalid_geometry_pixel_buffers_and_budgets_before_allocation() {
    assert_eq!(processor::geometry(0, 10), Err(ProcError::Invalid));
    assert_eq!(
        processor::geometry(usize::MAX, 10),
        Err(ProcError::Oversized)
    );
    assert_eq!(processor::geometry(28, 5628), Err(ProcError::AspectRatio));
    let g = processor::geometry(84, 112).unwrap();
    g.fits(12, config::CONTEXT - 12, config::CONTEXT).unwrap();
    assert_eq!(
        g.fits(12, config::CONTEXT - 11, config::CONTEXT),
        Err(ProcError::ContextExceeded)
    );
    assert_eq!(g.fits(11, 0, config::CONTEXT), Err(ProcError::ImageBudget));
    assert_eq!(
        processor::prepare_rgb(
            &Rgb {
                height: 84,
                width: 112,
                pixels: Vec::new()
            },
            6144
        ),
        Err(ProcError::BadPixels)
    );
    assert_eq!(
        processor::prepare_rgb(
            &Rgb {
                height: 84,
                width: 112,
                pixels: Vec::new()
            },
            1
        ),
        Err(ProcError::ImageBudget)
    );
}

// ===== ocr_test.zig =====

struct Fixture {
    text: String,
    original: [usize; 2],
    frame: [usize; 2],
    prompt_sha256: String,
}

fn fixture(text: &str) -> Fixture {
    let v: Value = serde_json::from_str(text).unwrap();
    Fixture {
        text: v["text"].as_str().unwrap().to_string(),
        original: [
            v["original"][0].as_u64().unwrap() as usize,
            v["original"][1].as_u64().unwrap() as usize,
        ],
        frame: [
            v["frame"][0].as_u64().unwrap() as usize,
            v["frame"][1].as_u64().unwrap() as usize,
        ],
        prompt_sha256: v["prompt_sha256"].as_str().unwrap().to_string(),
    }
}

fn page(text: &str) -> String {
    let blocks = ocr::parse(text);
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].kind, ocr::Kind::Page);
    assert!(blocks[0].quad.is_none());
    blocks[0].content.clone()
}

#[test]
fn glm_ocr_reader_the_text_oracle_reads_as_one_page_block_under_the_served_prompt() {
    let f = fixture(TEXT_JSON);
    let digest: String = Sha256::digest(ocr::PROMPT.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(f.prompt_sha256, digest);
    let content = page(&f.text);
    for line in ["TensorFold OCR test", "Invoice 0042", "Total: 123.45 USD"] {
        assert!(content.contains(line), "{line}");
    }
}

#[test]
fn glm_ocr_reader_the_table_oracle_reads_as_a_pipe_table() {
    let f = fixture(TABLE_JSON);
    assert_eq!(
        page(&f.text),
        "| Item | Quantity |\n| --- | --- |\n| Apples | 3 |\n| Pears | 5 |"
    );
}

#[test]
fn glm_ocr_reader_the_page_markdown_is_the_models_reply_but_html_tables_and_math_change() {
    let f = fixture(TEXT_JSON);
    assert_eq!(f.text.trim(), page(&f.text));
    let markdown = "# Invoice 0042\n\n- Apples: 3\n- Pears: 5\n\n| Item | Qty |\n| --- | --- |\n| Apples | 3 |\n\nArea $\\pi r^2$, `code`";
    assert_eq!(markdown, page(&format!("\n{markdown}\n\n")));
    let table = fixture(TABLE_JSON);
    assert_eq!(
        "| Item | Quantity |\n| --- | --- |\n| Apples | 3 |\n| Pears | 5 |",
        page(&table.text)
    );
    assert_eq!(
        "Area $\\pi r^2$ and\n$$ x $$",
        page("Area \\(\\pi r^2\\) and\n\\[ x \\]")
    );
}

#[test]
fn glm_ocr_reader_empty_text_is_an_empty_page() {
    for text in ["", " \n\t "] {
        assert_eq!(ocr::parse(text).len(), 0);
    }
}

#[test]
fn glm_ocr_reader_tables_inside_the_page_and_latex_delimiters_become_markdown() {
    let cases = [
        ("  plain text\n", "plain text"),
        (
            "Area \\(\\pi r^2\\) and\n\\[ E = mc^2 \\]",
            "Area $\\pi r^2$ and\n$$ E = mc^2 $$",
        ),
        ("open \\( stays and \\[ too", "open \\( stays and \\[ too"),
        (
            "Before <table><tr><td>a</td><td>b</td></tr></table> after",
            "Before\n\n| a | b |\n| --- | --- |\n\nafter",
        ),
        (
            "<table><tr><td colspan=\"2\">ab</td></tr><tr><td>1</td><td>2</td></tr></table>\n\n<table><tr><td>x</td></tr></table>",
            "<table><tr><td colspan=\"2\">ab</td></tr><tr><td>1</td><td>2</td></tr></table>\n\n| x |\n| --- |",
        ),
        (
            "<table><tr><td>\\(x\\)</td></tr></table>",
            "| $x$ |\n| --- |",
        ),
        (
            "<table><tr><td>\\[ y \\]</td><td>b</td></tr></table>",
            "| $$ y $$ | b |\n| --- | --- |",
        ),
        (
            "<table><tr><td>[x](y)</td><td>*not bold*</td><td>a_b</td></tr></table>",
            "| \\[x\\](y) | \\*not bold\\* | a_b |\n| --- | --- | --- |",
        ),
        (
            "kept <table><td>a</td></table> as written",
            "kept <table><td>a</td></table> as written",
        ),
        ("cut <table><tr><td>a", "cut <table><tr><td>a"),
    ];
    for (input, want) in cases {
        assert_eq!(page(input), want, "{input}");
    }
}

#[test]
fn glm_ocr_reader_many_unclosed_math_openers_stay_as_written() {
    for opener in ["\\(", "\\["] {
        let text = opener.repeat(32768);
        assert_eq!(page(&text), text);
    }
    let openers = "\\[".repeat(64);
    let mixed = format!("{openers} \\(x\\)");
    assert_eq!(page(&mixed), format!("{openers} $x$"));
}

#[test]
fn glm_ocr_reader_code_blocks_and_code_spans_stay_verbatim() {
    let table = "<table><tr><td>a</td></tr></table>";
    let cases = [
        (
            format!("```python\nprint(r\"\\(x\\)\")\n{table}\n```\nafter \\(y\\)"),
            format!("```python\nprint(r\"\\(x\\)\")\n{table}\n```\nafter $y$"),
        ),
        (
            format!("~~~~\n\\[ z \\]\n~~~\nstill code {table}"),
            format!("~~~~\n\\[ z \\]\n~~~\nstill code {table}"),
        ),
        (
            format!("use `\\(x\\)` and ``{table}`` here \\(y\\)"),
            format!("use `\\(x\\)` and ``{table}`` here $y$"),
        ),
        (
            "`\\(a\\)` then ` lone \\(z\\)".to_string(),
            "`\\(a\\)` then ` lone $z$".to_string(),
        ),
        (
            "a `` b ` c `` \\(x\\)".to_string(),
            "a `` b ` c `` $x$".to_string(),
        ),
        (
            "x ``` inline ``` and ``` open \\(x\\)".to_string(),
            "x ``` inline ``` and ``` open $x$".to_string(),
        ),
        (
            "text\n``` fence to the end \\(x\\)".to_string(),
            "text\n``` fence to the end \\(x\\)".to_string(),
        ),
        (
            "intro\n  ~~~python\nprint(r\"\\(x\\)\")\n  ~~~".to_string(),
            "intro\n  ~~~python\nprint(r\"\\(x\\)\")\n  ~~~".to_string(),
        ),
        (
            "```\n\\(x\\)\n   ```\nafter \\(y\\)".to_string(),
            "```\n\\(x\\)\n   ```\nafter $y$".to_string(),
        ),
        (
            "x\n    ```\n\\(x\\)".to_string(),
            "x\n    ```\n$x$".to_string(),
        ),
        (
            "lead `\n\n~~~text\n`\n~~~\nafter \\(y\\)".to_string(),
            "lead `\n\n~~~text\n`\n~~~\nafter $y$".to_string(),
        ),
        (
            "a `b\n\nc` \\(x\\)".to_string(),
            "a `b\n\nc` $x$".to_string(),
        ),
        (
            "<table><tr><td>`x`</td><td>\\(y\\)</td></tr></table>".to_string(),
            "| \\`x\\` | $y$ |\n| --- | --- |".to_string(),
        ),
        (
            "<table><tr><td>`\\(x\\)`</td></tr></table>".to_string(),
            "| \\`\\\\(x\\\\)\\` |\n| --- |".to_string(),
        ),
        (
            "bad <table><td>`\\(x\\)` \\(y\\)</td></table>".to_string(),
            "bad <table><td>`\\(x\\)` $y$</td></table>".to_string(),
        ),
        (
            "<table> `\\(x\\)` and <table> again".to_string(),
            "<table> `\\(x\\)` and <table> again".to_string(),
        ),
    ];
    for (input, want) in cases {
        assert_eq!(page(&input), want, "{input}");
    }
}

#[test]
fn glm_ocr_reader_prepare_reports_the_processors_resized_size_as_the_frame() {
    for json in [TEXT_JSON, TABLE_JSON] {
        let f = fixture(json);
        let rgb = vec![255u8; f.original[0] * f.original[1] * 3];
        let p = processor::prepare_rgb(
            &Rgb {
                width: f.original[0],
                height: f.original[1],
                pixels: rgb,
            },
            6144,
        )
        .unwrap();
        let prepared = ocr::prepared(&p);
        assert_eq!(
            ocr::Size {
                width: f.frame[0],
                height: f.frame[1]
            },
            prepared.frame
        );
        assert_eq!(
            p.geometry.w * p.geometry.h,
            prepared.frame.width * prepared.frame.height
        );
        assert_eq!(prepared.gw as usize * 14, prepared.frame.width);
    }
}

// ===== hip_weights.zig =====

/// Mirrors `hip_weights.zig:69` "GLM-OCR HIP weights: full schema stays aligned
/// and inside its admitted budget".
#[test]
fn glm_ocr_hip_weights_full_schema_stays_aligned_and_inside_its_admitted_budget() {
    let layout = Layout::init().unwrap();
    assert_eq!(layout.count(), 526);
    let mut end: usize = 0;
    for (_, place) in &layout.tensors {
        assert_eq!(place.offset % 256, 0);
        assert!(place.offset >= end);
        end = place.offset + place.bytes;
    }
    assert_eq!(layout.bytes, end);
    assert_eq!(layout.check_budget(layout.bytes), Ok(()));
    assert_eq!(
        layout.check_budget(layout.bytes - 1),
        Err(PlanError::GlmOcrWeightsDoNotFit)
    );
}

// ===== hip_engine.zig =====

/// Mirrors `hip_engine.zig:131` "GLM-OCR native admission: cache budgets are
/// finite and fit after planned lanes".
#[test]
fn glm_ocr_native_admission_cache_budgets_are_finite_and_fit_after_planned_lanes() {
    assert_eq!(hip_plan::cache_budget(None, 4 << 30, 8), Ok(1 << 30));
    assert_eq!(hip_plan::cache_budget(None, 123, 8), Ok(123));
    assert_eq!(hip_plan::cache_budget(Some(1.0), 0, 0), Ok(0));
    assert_eq!(hip_plan::cache_budget(Some(0.0), 0, 8), Ok(0));
    assert_eq!(
        hip_plan::cache_budget(Some(1.0), 123, 8),
        Err(PlanError::GlmOcrPromptCacheDoesNotFit)
    );
    for g in [-1.0, f64::NAN, f64::INFINITY, (1u64 << 32) as f64] {
        assert_eq!(
            hip_plan::cache_budget(Some(g), 4 << 30, 8),
            Err(PlanError::BadCacheBudget)
        );
    }
}

/// Port-added: `Engine.load`'s lane plan arithmetic (`hip_engine.zig:34-46`) and
/// the standalone `hip_native.zig:26` refusal wording.
#[test]
fn glm_ocr_engine_plan_and_native_refusal_wording() {
    let gib = 1usize << 30;
    // fixed+one lane must fit; eight lanes are capped to four unless fixed
    assert_eq!(
        hip_plan::engine_plan(
            12 * gib,
            12 * gib,
            gib,
            4 * gib,
            gib,
            8,
            false,
            false,
            None,
            8
        ),
        Ok(hip_plan::EnginePlan {
            streams: 4,
            cache_bytes: gib,
            cache_slots: 8
        })
    );
    assert_eq!(
        hip_plan::engine_plan(3 * gib, 3 * gib, 0, 2 * gib, gib, 2, true, true, None, 8),
        Err(PlanError::GlmOcrParallelDoesNotFit)
    );
    assert_eq!(
        hip_plan::engine_plan(gib, gib, 0, gib, gib, 1, false, false, None, 8),
        Err(PlanError::GlmOcrModelDoesNotFit)
    );
    assert_eq!(hip_plan::refusal(2, None), Some(hip_plan::TP_REFUSAL));
    assert_eq!(hip_plan::refusal(1, Some(1)), Some(hip_plan::MTP_REFUSAL));
    assert_eq!(hip_plan::refusal(1, Some(0)), None);
    assert_eq!(hip_plan::MODEL_TYPE, "glm_ocr");
    assert_eq!(hip_plan::FORMATS, &["bf16"]);
    assert_eq!(hip_plan::DEFAULT_CONTEXT, 8192);
}

// ===== hip_native.zig =====

/// Mirrors `hip_native.zig:91` "GLM-OCR native admission: unsupported requests
/// fail before checkpoint or driver access".
#[test]
fn glm_ocr_native_admission_unsupported_requests_fail_before_checkpoint_or_driver_access() {
    let dir = Path::new("/nonexistent/glm-ocr");
    let cases = [
        OpenRequest {
            world: 2,
            streams: 2,
            ..OpenRequest::default()
        },
        OpenRequest {
            cache_gib: Some(f64::INFINITY),
            streams: 2,
            ..OpenRequest::default()
        },
        OpenRequest {
            fixed: true,
            streams: 5,
            ..OpenRequest::default()
        },
        OpenRequest {
            max_images: 0,
            streams: 2,
            ..OpenRequest::default()
        },
    ];
    for req in cases {
        let why = hip_plan::open_admission(req, dir).unwrap_err();
        assert!(!why.is_empty());
        assert!(!why.contains("checkpoint"), "{why}");
    }
    let why = hip_plan::open_admission(OpenRequest::default(), dir).unwrap_err();
    assert!(why.contains("checkpoint"), "{why}");
}

// ===== hip_snapshot.zig =====

/// Mirrors `hip_snapshot.zig:43` "GLM-OCR HIP snapshot: incompatible arithmetic
/// and budgets fail before copying".
#[test]
fn glm_ocr_hip_snapshot_incompatible_arithmetic_and_budgets_fail_before_copying() {
    let source_len = 20;
    assert_eq!(
        hip_plan::snapshot_take_check(source_len, 2, 20, 20, 0),
        Err(PlanError::BadPromptSnapshot)
    );
    assert_eq!(
        hip_plan::snapshot_take_check(source_len, 2, 19, 20, 0),
        Err(PlanError::GlmOcrSnapshotDoesNotFit)
    );
    assert_eq!(
        hip_plan::snapshot_restore_check(10, 20, 11, 10, 21),
        Err(PlanError::GlmOcrPromptShapeChanged)
    );
    assert_eq!(
        hip_plan::snapshot_restore_check(10, 20, 11, 9, 20),
        Err(PlanError::GlmOcrPromptShapeChanged)
    );
    assert_eq!(hip_plan::snapshot_restore_check(10, 20, 11, 10, 20), Ok(()));
    assert_eq!(hip_plan::snapshot_bytes(10), 11 * 16 * 1024 * 4 + 1536 * 2);
    // the cache-length guard of Snapshot.restore
    assert_eq!(
        hip_plan::snapshot_restore_check(10, 20, 10, 10, 20),
        Err(PlanError::GlmOcrPromptShapeChanged)
    );
}

// ===== hip_input.zig =====

/// Mirrors `hip_input.zig:94` "GLM-OCR HIP input: malformed tokens, geometry and
/// budgets fail before device allocation".
#[test]
fn glm_ocr_hip_input_malformed_tokens_geometry_and_budgets_fail_before_device_allocation() {
    let empty: [Prepared; 0] = [];
    assert_eq!(
        hip_plan::validate_input(&[1], &empty, 2, 4096),
        Err(PlanError::Invalid)
    );
    assert_eq!(
        hip_plan::validate_input(&[], &empty, 0, 4096),
        Err(PlanError::Invalid)
    );
    assert_eq!(
        hip_plan::validate_input(&[config::VOCAB as u32], &empty, 0, 4096),
        Err(PlanError::Invalid)
    );
    assert_eq!(
        hip_plan::validate_input(&[1], &empty, 0, 0),
        Err(PlanError::GlmOcrInputDoesNotFit)
    );
    let malformed = Prepared {
        geometry: Geometry { h: 28, w: 28 },
        pixels: Vec::new(),
        hash: 0,
    };
    assert_eq!(
        hip_plan::validate_input(&[1], std::slice::from_ref(&malformed), 0, 4096),
        Err(PlanError::Invalid)
    );
    assert_eq!(
        hip_plan::validate_input(&[config::IMAGE_TOKEN], &empty, 0, 4096),
        Err(PlanError::BadImageSpan)
    );
}

// ===== hip_vision.zig =====

/// Mirrors `hip_vision.zig:155` "GLM-OCR HIP vision admission: geometry and
/// scratch budget are refused before device calls".
#[test]
fn glm_ocr_hip_vision_admission_geometry_and_scratch_budget_are_refused_before_device_calls() {
    assert_eq!(hip_plan::vision_scratch(0, 2, 0), Err(PlanError::Invalid));
    assert_eq!(
        hip_plan::vision_scratch(24580, 2, 0),
        Err(PlanError::Invalid)
    );
    assert_eq!(hip_plan::vision_scratch(4, 3, 0), Err(PlanError::Invalid));
    assert_eq!(
        hip_plan::vision_scratch(2344, 1172, 0),
        Err(PlanError::Invalid)
    );
    assert_eq!(
        hip_plan::vision_scratch(2340, 1170, 0),
        Err(PlanError::GlmOcrVisionDoesNotFit)
    );
    // the fitting scratch closes at the filter's end and stays inside its budget
    let plan = hip_plan::vision_scratch(2340, 1170, usize::MAX).unwrap();
    assert_eq!(plan.offsets[0], 0);
    assert_eq!(
        plan.lse,
        2340 * (1024 + 1024 + 3072 + 1024 + 1024 + 1024 + 1024 + 4096 + 4096 + 1024 + 1024) * 2
    );
    assert_eq!(plan.counter, plan.lse + 2340 * 16 * 4);
    assert_eq!(plan.inverse, plan.counter + 256);
    assert_eq!(plan.filter, plan.counter + 512);
    assert_eq!(plan.bytes, plan.filter + 1536 * 1024 * 4 * 2);
}

// ===== hip_text.zig =====

/// Mirrors `hip_text.zig:80` "GLM-OCR HIP decoder: cache and text budgets refuse
/// before device allocation".
#[test]
fn glm_ocr_hip_decoder_cache_and_text_budgets_refuse_before_device_allocation() {
    let stream = Stream {
        runtime: 1,
        handle: 0,
    };
    assert_eq!(hip_bounds::logits_rows(0, 0), Err(BoundsError::Invalid));
    assert_eq!(hip_bounds::logits_rows(0, 33), Err(BoundsError::Invalid));
    assert_eq!(Cache::init(stream, 0, 0), Err(BoundsError::Invalid));
    assert_eq!(
        Cache::init(stream, config::CONTEXT + 1, 0),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        Cache::init(stream, 512, 0),
        Err(BoundsError::GlmOcrCacheDoesNotFit)
    );
    assert_eq!(hip_bounds::graph_init(0, 0), Err(BoundsError::Invalid));
    assert_eq!(
        hip_bounds::graph_init(512, 0),
        Err(BoundsError::GlmOcrTextDoesNotFit)
    );
    let mut cache = Cache {
        stream,
        buffer_runtime: 1,
        ptr: Some(1),
        buffer_len: Cache::bytes(8),
        capacity: 8,
        len: 5,
    };
    assert_eq!(cache.truncate(6), Err(BoundsError::Invalid));
    assert_eq!(cache.truncate(3), Ok(()));
    assert_eq!(cache.len, 3);
    // port-added: the layout is aligned and its logits rows cap at 32
    let layout = hip_bounds::graph_layout(512).unwrap();
    assert_eq!(layout.logit_rows, 32);
    assert_eq!(layout.offsets[0], 0);
    assert_eq!(layout.lse, layout.offsets[8] + 512 * config::FFN * 2);
    assert_eq!(layout.inverse % 256, 0);
    assert_eq!(layout.logits, layout.inverse + 512);
    assert_eq!(layout.bytes, layout.logits + 32 * config::VOCAB * 2);
    assert_eq!(hip_bounds::inverse_frequencies()[0], 1.0);
    assert_eq!(hip_bounds::inverse_frequencies().len(), 64);
}

/// Mirrors `hip_text.zig:102` "GLM-OCR HIP decoder: all row segments are validated
/// before a shared forward".
#[test]
fn glm_ocr_hip_decoder_all_row_segments_are_validated_before_a_shared_forward() {
    let stream = Stream {
        runtime: 1,
        handle: 0,
    };
    let max_rows = 8;
    let bytes = max_rows * config::LAYERS * config::KV * 4;
    let mut first = Cache {
        stream,
        buffer_runtime: 1,
        ptr: Some(0x3000),
        buffer_len: bytes,
        capacity: max_rows,
        len: 3,
    };
    let second = Cache {
        stream,
        buffer_runtime: 1,
        ptr: Some(0x4000),
        buffer_len: bytes,
        capacity: max_rows,
        len: 0,
    };
    let one = Segment {
        cache: &first,
        embeddings: 0x1000,
        positions: 0x100000,
        rows: 2,
        phase: Phase::Prompt,
        prefix_rows: 0,
    };
    let two = Segment {
        cache: &second,
        embeddings: 0x2000,
        positions: 0x200000,
        rows: 3,
        phase: Phase::Prompt,
        prefix_rows: 0,
    };
    assert_eq!(
        hip_bounds::validate_segments(max_rows, stream, &[one, two]),
        Ok(5)
    );
    assert_eq!(
        hip_bounds::validate_segments(max_rows, stream, &[]),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::validate_segments(max_rows, stream, &[one, one]),
        Err(BoundsError::Invalid)
    );
    let mut bad = two;
    bad.rows = 7;
    assert_eq!(
        hip_bounds::validate_segments(max_rows, stream, &[one, bad]),
        Err(BoundsError::Invalid)
    );
    let mut resumed = one;
    resumed.rows = 6;
    resumed.prefix_rows = 3;
    assert_eq!(
        hip_bounds::validate_segments(max_rows, stream, &[resumed]),
        Ok(6)
    );
    resumed.phase = Phase::Decode;
    assert_eq!(
        hip_bounds::validate_segments(max_rows, stream, &[resumed]),
        Err(BoundsError::Invalid)
    );
    resumed.phase = Phase::Prompt;
    resumed.prefix_rows = 2;
    assert_eq!(
        hip_bounds::validate_segments(max_rows, stream, &[resumed]),
        Err(BoundsError::Invalid)
    );
    resumed.prefix_rows = resumed.rows;
    assert_eq!(
        hip_bounds::validate_segments(max_rows, stream, &[resumed]),
        Err(BoundsError::Invalid)
    );
    let alias = first;
    bad = two;
    bad.cache = &alias;
    assert_eq!(
        hip_bounds::validate_segments(max_rows, stream, &[one, bad]),
        Err(BoundsError::Invalid)
    );
    bad = two;
    bad.positions = 0;
    assert_eq!(
        hip_bounds::validate_segments(max_rows, stream, &[one, bad]),
        Err(BoundsError::Invalid)
    );
    bad = two;
    bad.embeddings = u64::MAX - 1;
    assert_eq!(
        hip_bounds::validate_segments(max_rows, stream, &[one, bad]),
        Err(BoundsError::Invalid)
    );
    assert_eq!(first.len, 3);
    assert_eq!(second.len, 0);
    assert_eq!(first.copy_prefix(&second, 1), Err(BoundsError::Invalid));
    assert_eq!(first.copy_prefix(&alias, 2), Err(BoundsError::Invalid));
    let mut damaged = second;
    damaged.buffer_len -= 2;
    assert_eq!(first.copy_prefix(&damaged, 0), Err(BoundsError::Invalid));
    assert_eq!(first.len, 3);
    assert_eq!(first.copy_prefix_self(2), Ok(()));
    assert_eq!(first.len, 2);
    assert_eq!(first.copy_prefix(&second, 0), Ok(()));
    assert_eq!(first.len, 0);
}

// ===== hip_ops.zig =====

/// Mirrors `hip_ops.zig:200` "GLM-OCR HIP ops: bias shape and aliases are refused
/// before device calls".
#[test]
fn glm_ocr_hip_ops_bias_shape_and_aliases_are_refused_before_device_calls() {
    assert_eq!(hip_bounds::ops_load_on(-1), Err(BoundsError::Invalid));
    assert_eq!(
        hip_bounds::add_bias_check(2, 4, 0, 1),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::add_bias_check(2, 4, 1, 0),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::add_bias_check(2, 4, 1, 10),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::add_bias_check(3, 1000, 1, 10),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::add_bias_check(2, 1000, usize::MAX, 10),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::cast_bf16_check(100, 102, 32),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::add_check(100, 1000, 102, 32),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::silu_mul_check(100, 1000, 102, 32),
        Err(BoundsError::Invalid)
    );
    assert_eq!(hip_bounds::gelu_check(0, 32), Err(BoundsError::Invalid));
    assert_eq!(
        hip_bounds::merge_check(100, 100, 4, 1024),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::split_qkv_check(100, 10000, 10000, 20000, 4, 1024),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::norm_check(100, 10000, None, 102, 4, 1024),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::vision_rope_check(100, 102, 4, 2),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::text_rope_check(100, 102, 10000, 4, 16),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::silu_mul_packed_check(100, 102, 1),
        Err(BoundsError::Invalid)
    );
    assert_eq!(
        hip_bounds::silu_mul_packed_check(100, 100000, usize::MAX),
        Err(BoundsError::Invalid)
    );
}
