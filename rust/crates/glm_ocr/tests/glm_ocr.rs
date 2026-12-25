//! GLM-OCR device-free host tests mirroring `zig/src/families/glm_ocr/{host_test,ocr_test}.zig`.

use serde_json::Value;
use sha2::{Digest, Sha256};
use tensorfold_core::picture::Rgb;
use tensorfold_glm_ocr::config::{self, Error as ConfigError};
use tensorfold_glm_ocr::ocr;
use tensorfold_glm_ocr::positions::{self, Error as PosError};
use tensorfold_glm_ocr::processor::{self, Error as ProcError, Geometry};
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
        ("\"num_nextn_predict_layers\": 1", "\"num_nextn_predict_layers\": 0"),
        ("\"partial_rotary_factor\": 1.0", "\"partial_rotary_factor\": 0.5"),
        ("\"rope_type\": \"axial\"", "\"rope_type\": \"default\""),
        ("\"spatial_merge_size\": 2", "\"spatial_merge_size\": 4"),
        ("\"in_channels\": 3", "\"in_channels\": 1"),
        ("\"model_type\": \"glm_ocr\"", "\"model_type\": \"glm_ocr\", \"quantization_config\": {}"),
        ("59253", "59254"),
    ] {
        let bad = replace(VALID, from, to);
        assert_eq!(config::validate(&bad), Err(ConfigError::UnsupportedGlmOcrConfig), "{from} -> {to}");
    }
    assert_eq!(config::validate("[]"), Err(ConfigError::BadGlmOcrConfig));
}

#[test]
fn glm_ocr_admits_legacy_vision_defaults_without_changing_the_graph() {
    let mut doc: Value = serde_json::from_str(VALID).unwrap();
    let vision = doc.get_mut("vision_config").unwrap().as_object_mut().unwrap();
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
        assert_eq!(config::validate_processor(&bad), Err(ConfigError::UnsupportedGlmOcrConfig), "{from} -> {to}");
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
        assert_eq!(schema::validate(&names), Err(SchemaError::BadGlmOcrTensor), "{name}");
        let slot = names.get_mut(name).unwrap();
        *slot = original.clone();
        slot.dtype = DType::F16;
        assert_eq!(schema::validate(&names), Err(SchemaError::BadGlmOcrTensor), "{name}");
        *names.get_mut(name).unwrap() = original;
    }
    names.insert(
        "unused.weight".into(),
        schema::Entry { dtype: DType::BF16, shape: vec![1] },
    );
    assert_eq!(schema::validate(&names), Err(SchemaError::UnexpectedGlmOcrTensor));
    names.remove("unused.weight");
    names.remove("model.visual.patch_embed.proj.bias");
    assert_eq!(schema::validate(&names), Err(SchemaError::MissingGlmOcrTensor));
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
        assert_eq!(cell["tokens"].as_u64().unwrap() as usize, p.geometry.tokens());
        let mut bytes = Vec::with_capacity(p.pixels.len() * 4);
        for v in &p.pixels {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let digest: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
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
    let ids: Vec<u32> = f["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let grids: Vec<[usize; 3]> = f["grids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| {
            let a = g.as_array().unwrap();
            [a[0].as_u64().unwrap() as usize, a[1].as_u64().unwrap() as usize, a[2].as_u64().unwrap() as usize]
        })
        .collect();
    let expected: Vec<[i32; 3]> = f["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let a = r.as_array().unwrap();
            [a[0].as_i64().unwrap() as i32, a[1].as_i64().unwrap() as i32, a[2].as_i64().unwrap() as i32]
        })
        .collect();
    let images: Vec<Geometry> = grids
        .iter()
        .map(|g| Geometry { h: g[1] * 14, w: g[2] * 14 })
        .collect();
    let mut rows = vec![[0i32; 3]; ids.len()];
    let result = positions::fill(&ids, &images, &mut rows).unwrap();
    assert_eq!(f["delta"].as_i64().unwrap() as i32, result.delta);
    assert_eq!(rows, expected);
    assert_eq!(positions::fill(&ids, &images[..1], &mut rows), Err(PosError::BadImageSpan));
    let mut corrupt = ids.clone();
    corrupt[3] = 7;
    assert_eq!(positions::fill(&corrupt, &images, &mut rows), Err(PosError::BadImageSpan));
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
    assert_eq!(processor::geometry(usize::MAX, 10), Err(ProcError::Oversized));
    assert_eq!(processor::geometry(28, 5628), Err(ProcError::AspectRatio));
    let g = processor::geometry(84, 112).unwrap();
    g.fits(12, config::CONTEXT - 12, config::CONTEXT).unwrap();
    assert_eq!(g.fits(12, config::CONTEXT - 11, config::CONTEXT), Err(ProcError::ContextExceeded));
    assert_eq!(g.fits(11, 0, config::CONTEXT), Err(ProcError::ImageBudget));
    assert_eq!(
        processor::prepare_rgb(&Rgb { height: 84, width: 112, pixels: Vec::new() }, 6144),
        Err(ProcError::BadPixels)
    );
    assert_eq!(
        processor::prepare_rgb(&Rgb { height: 84, width: 112, pixels: Vec::new() }, 1),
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
        ("Area \\(\\pi r^2\\) and\n\\[ E = mc^2 \\]", "Area $\\pi r^2$ and\n$$ E = mc^2 $$"),
        ("open \\( stays and \\[ too", "open \\( stays and \\[ too"),
        (
            "Before <table><tr><td>a</td><td>b</td></tr></table> after",
            "Before\n\n| a | b |\n| --- | --- |\n\nafter",
        ),
        (
            "<table><tr><td colspan=\"2\">ab</td></tr><tr><td>1</td><td>2</td></tr></table>\n\n<table><tr><td>x</td></tr></table>",
            "<table><tr><td colspan=\"2\">ab</td></tr><tr><td>1</td><td>2</td></tr></table>\n\n| x |\n| --- |",
        ),
        ("<table><tr><td>\\(x\\)</td></tr></table>", "| $x$ |\n| --- |"),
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
