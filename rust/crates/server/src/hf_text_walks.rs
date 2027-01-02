//! HfText's checkpoint EOS and hidden_tools template walks.
//!
//! Mirrors `zig/src/server/hf_eos_test.zig` (3 walks) and
//! `zig/src/server/hf_hidden_tools_test.zig` (1 walk) over the ported
//! `hf_text::HfText` loader and renderer, using the inline fixture files.

use crate::hf_eos_fixture::{Fixture, GENERATION};
use crate::hf_text::{HfText, LoadError, RenderOptions};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> TmpDir {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "tf-hf-walks-{}-{}-{}",
            tag,
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("temp dir");
        TmpDir(path)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Mirrors `hf_eos_test.zig:6`: HfText loads both declared EOS ids and a
/// missing generation document never makes pad an EOS.
#[test]
fn eos_policy_loads_both_declared_ids_and_missing_generation_leaves_pad_out() {
    for generation in [Some(GENERATION), None] {
        let f = Fixture::init(generation).expect("fixture");
        let mut problem = String::new();
        let loaded = HfText::load(f.path(), None, &mut problem).expect("load");
        let want: &[u32] = if generation.is_some() {
            &[127906, 127901]
        } else {
            &[127906]
        };
        assert_eq!(loaded.eos, want);
        f.deinit();
    }
}

/// Mirrors `hf_eos_test.zig:19`: malformed generation documents and
/// out-of-vocabulary EOS are named refusals, not panics or fallbacks.
#[test]
fn eos_policy_names_malformed_generation_and_out_of_vocabulary_ids() {
    for generation in [
        "{",
        "false",
        "null",
        r#"{"eos_token_id":-1}"#,
        r#"{"eos_token_id":128000}"#,
        r#"{"eos_token_id":4294967296}"#,
        r#"{"eos_token_id":[127906,true]}"#,
    ] {
        let f = Fixture::init(Some(generation)).expect("fixture");
        let mut problem = String::new();
        assert!(matches!(
            HfText::load(f.path(), None, &mut problem),
            Err(LoadError::Load)
        ));
        assert!(problem.contains("EOS"), "{generation}: {problem}");
        f.deinit();
    }
}

/// Mirrors `hf_eos_test.zig:33`: present model EOS and the model head bound
/// are validated as well as tokenizer ids.
#[test]
fn eos_policy_validates_model_eos_and_model_head_bound() {
    for model in [
        "{",
        r#"{"eos_token_id":[127906,false]}"#,
        r#"{"vocab_size":3,"eos_token_id":127906}"#,
    ] {
        let f = Fixture::init(Some(GENERATION)).expect("fixture");
        std::fs::write(f.path().join("config.json"), model).expect("config");
        let mut problem = String::new();
        assert!(matches!(
            HfText::load(f.path(), None, &mut problem),
            Err(LoadError::Load)
        ));
        assert!(problem.contains("EOS"), "{model}: {problem}");
        f.deinit();
    }
}

/// Mirrors `hf_hidden_tools_test.zig:6`: `chat_template_kwargs.hidden_tools`
/// reaches the template and only the tool block changes.
#[test]
fn hidden_tools_reach_the_template_and_only_the_tool_block_changes() {
    let tmp = TmpDir::new("hidden");
    std::fs::write(
        tmp.0.join("tokenizer.json"),
        r#"{"model":{"type":"BPE","vocab":{"H":0},"merges":[]},"added_tokens":[]}"#,
    )
    .unwrap();
    std::fs::write(
        tmp.0.join("chat_template.jinja"),
        r#"{%- if tools -%}<tools>{%- for tool in tools -%}{%- if not (hidden_tools is defined and tool.function.name in hidden_tools) -%}[{{ tool.function.name }}]{%- endif -%}{%- endfor -%}</tools>{%- endif -%}{%- for m in messages -%}{{ m.content }}{%- endfor -%}"#,
    )
    .unwrap();
    let mut problem = String::new();
    let t = HfText::load(&tmp.0, None, &mut problem).expect("load");
    let messages: Value =
        serde_json::from_str(r#"[{"role":"user","content":"u"}]"#).unwrap();
    let tools: Value = serde_json::from_str(
        r#"[{"type":"function","function":{"name":"alpha"}},{"type":"function","function":{"name":"beta"}}]"#,
    )
    .unwrap();
    let hidden: Value = serde_json::from_str(r#"["beta"]"#).unwrap();
    assert_eq!(
        t.render(
            &messages,
            RenderOptions {
                tools: Some(&tools),
                ..Default::default()
            },
            &mut problem
        )
        .unwrap()
        .text,
        "<tools>[alpha][beta]</tools>u"
    );
    assert_eq!(
        t.render(
            &messages,
            RenderOptions {
                tools: Some(&tools),
                hidden_tools: Some(&hidden),
                ..Default::default()
            },
            &mut problem
        )
        .unwrap()
        .text,
        "<tools>[alpha]</tools>u"
    );
}

/// Mirrors `hf_text_regex_test.zig:5`: a Clef checkpoint's `pretokenize_regex`
/// replaces tokenizer.json's Split, one that fails refuses, and non-Clef
/// checkpoints ignore the field. Adaptation: inline JSON is written into a
/// PID-unique temp dir; upstream's temp dir and arena are omitted.
#[test]
fn clef_pretokenize_regex_replaces_split_refuses_bad_and_others_ignore_it() {
    let tmp = TmpDir::new("regex");
    std::fs::write(
        tmp.0.join("tokenizer.json"),
        r#"{"pre_tokenizer":{"type":"Split","pattern":{"Regex":"\\p{L}+"},"behavior":"Isolated","invert":false},
 "model":{"type":"BPE","vocab":{"e":0,"\u0301":1,"t":2,"e\u0301":3,"te\u0301":4,"e\u0301te\u0301":5},
  "merges":["e \u0301","t e\u0301","e\u0301 te\u0301"]}}"#,
    )
    .unwrap();
    let word = "e\u{301}te\u{301}";
    for field in [
        r#"{"pretokenize_regex": "[\\p{L}\\p{M}]+"}"#,
        r#"{"pretokenize_regex": 3}"#,
    ] {
        std::fs::write(tmp.0.join("tokenizer_config.json"), field).unwrap();
        let mut problem = String::new();
        let t = HfText::load(&tmp.0, None, &mut problem).expect("load");
        assert_eq!(t.tok.encode(word), vec![0, 1, 2, 0, 1]);
    }
    std::fs::write(tmp.0.join("joint_head_config.json"), "{}").unwrap();
    for (config, want) in [
        ("{}", vec![0u32, 1, 2, 0, 1]),
        (r#"{"pretokenize_regex": "[\\p{L}\\p{M}]+"}"#, vec![5]),
    ] {
        std::fs::write(tmp.0.join("tokenizer_config.json"), config).unwrap();
        let mut problem = String::new();
        let t = HfText::load(&tmp.0, None, &mut problem).expect("load");
        assert_eq!(t.tok.encode(word), want);
    }
    for bad in [
        r#"{"pretokenize_regex": "[\\p{L}"}"#,
        r#"{"pretokenize_regex": 3}"#,
        r#"{"pretokenize_regex": ""}"#,
    ] {
        std::fs::write(tmp.0.join("tokenizer_config.json"), bad).unwrap();
        let mut problem = String::new();
        match HfText::load(&tmp.0, None, &mut problem) {
            Ok(_) => panic!("load must refuse {bad}"),
            Err(error) => assert!(matches!(error, LoadError::Load)),
        }
        assert!(problem.contains("pretokenize_regex"), "{bad}: {problem}");
    }
}
