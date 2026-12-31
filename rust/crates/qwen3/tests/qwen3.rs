//! Qwen3 host tests mirroring `zig/src/families/qwen3/{config,head,score,checks,names}.zig` tests.

use std::path::{Path, PathBuf};

use serde_json::Value;
use tensorfold_qwen3::checks::{self, Error as CheckError, InputPin};
use tensorfold_qwen3::config::{self, Error as ConfigError, Spec, EMBEDDING};
use tensorfold_qwen3::head::{self, Head, Rerank};
use tensorfold_qwen3::names;
use tensorfold_qwen3::score::{self, Error as ScoreError, Heads, Refusal, RowSource};

fn temp_dir(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("tf_qwen3_{tag}_{}_{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_safetensors(dir: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let mut data = Vec::new();
    let mut hdr = serde_json::Map::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        hdr.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, start + bytes.len()]
            }),
        );
    }
    let h = serde_json::to_string(&Value::Object(hdr)).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(h.as_bytes());
    out.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), out).unwrap();
}

// ===== config.zig =====

#[test]
fn the_8b_embedding_and_reranker_configs_give_their_geometry() {
    let s = config::parse(EMBEDDING).unwrap();
    assert_eq!(
        s,
        Spec {
            layers: 36,
            hidden: 4096,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            inter: 12288,
            vocab: 151665,
            eps: 1e-6,
            theta: 1e6,
            max_positions: 40960,
            tied: false,
        }
    );
    let reranker = EMBEDDING.replace("\"vocab_size\": 151665", "\"vocab_size\": 151669");
    assert_eq!(config::parse(&reranker).unwrap().vocab, 151669);
    let older = EMBEDDING.replace("\"head_dim\": 128, ", "");
    assert_ne!(older, EMBEDDING);
    assert_eq!(config::parse(&older).unwrap().head_dim, 128);
}

#[test]
fn each_feature_the_forward_does_not_run_is_refused_by_name_and_malformed_key_is_invalid() {
    let cases: [(&str, &str, ConfigError); 15] = [
        ("\"model_type\": \"qwen3\"", "\"model_type\": \"qwen3_moe\"", ConfigError::UnsupportedConfig),
        ("\"attention_bias\": false", "\"attention_bias\": true", ConfigError::UnsupportedConfig),
        ("\"use_sliding_window\": false", "\"use_sliding_window\": true", ConfigError::UnsupportedConfig),
        ("\"rope_scaling\": null", "\"rope_scaling\": {\"type\": \"yarn\", \"factor\": 4}", ConfigError::UnsupportedConfig),
        ("\"head_dim\": 128", "\"head_dim\": 512", ConfigError::UnsupportedConfig),
        ("\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"", ConfigError::UnsupportedConfig),
        ("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 7", ConfigError::UnsupportedConfig),
        ("\"model_type\": \"qwen3\",", "", ConfigError::InvalidConfig),
        ("\"hidden_size\": 4096", "\"hidden_size\": 0", ConfigError::InvalidConfig),
        ("\"num_hidden_layers\": 36", "\"num_hidden_layers\": \"36\"", ConfigError::InvalidConfig),
        ("\"intermediate_size\": 12288,", "", ConfigError::InvalidConfig),
        ("\"rms_norm_eps\": 1e-06", "\"rms_norm_eps\": 0", ConfigError::InvalidConfig),
        ("\"rope_theta\": 1000000", "\"rope_theta\": \"1e6\"", ConfigError::InvalidConfig),
        ("\"tie_word_embeddings\": false", "\"tie_word_embeddings\": 0", ConfigError::InvalidConfig),
        ("\"hidden_act\": \"silu\",", "", ConfigError::InvalidConfig),
    ];
    for (from, to, want) in cases {
        let bytes = EMBEDDING.replace(from, to);
        assert_ne!(bytes, EMBEDDING);
        assert_eq!(config::parse(&bytes), Err(want), "{from} -> {to}");
    }
    assert_eq!(config::parse("[1]").unwrap_err(), ConfigError::InvalidConfig);
    assert_eq!(config::parse("{not json").unwrap_err(), ConfigError::InvalidConfig);
}

// ===== head.zig =====

#[test]
fn the_window_halves_to_fit_the_room_down_to_the_least_window() {
    let mut count = |w: usize| Ok::<usize, ()>(w * 10);
    assert_eq!(head::fit_window(32768, 327680, 2048, &mut count).unwrap(), Some(32768));
    assert_eq!(head::fit_window(32768, 100000, 2048, &mut count).unwrap(), Some(8192));
    assert_eq!(head::fit_window(32768, 20480, 2048, &mut count).unwrap(), Some(2048));
    assert_eq!(head::fit_window(32768, 20479, 2048, &mut count).unwrap(), None);
    assert_eq!(head::fit_window(1000, 10000, 2048, &mut count).unwrap(), Some(1000));
    assert_eq!(head::fit_window(1000, 9999, 2048, &mut count).unwrap(), None);
}

#[test]
fn a_pooling_folder_declares_the_embedding_head_last_token_only_normalized_when_modules_says_so() {
    let dir = temp_dir("pooling");
    let mut problem = String::new();
    assert_eq!(head::head_of(&dir, "HIP", &mut problem), Err(head::Refused::Refused));
    assert_eq!(
        problem,
        format!(
            "qwen3 on HIP serves sentence-transformers embedding checkpoints: {} has no 1_Pooling/config.json",
            dir.display()
        )
    );
    assert_eq!(head::head_of(&dir, "CUDA", &mut problem), Err(head::Refused::Refused));
    assert!(problem.starts_with("qwen3 on CUDA serves "));
    std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
    let last = r#"{"word_embedding_dimension": 4096, "pooling_mode_cls_token": false, "pooling_mode_mean_tokens": false,
 "pooling_mode_max_tokens": false, "pooling_mode_mean_sqrt_len_tokens": false,
 "pooling_mode_weightedmean_tokens": false, "pooling_mode_lasttoken": true, "include_prompt": true}"#;
    std::fs::write(dir.join("1_Pooling/config.json"), last).unwrap();
    assert_eq!(head::head_of(&dir, "HIP", &mut problem), Ok(Head::Embedding { normalize: false }));
    std::fs::write(
        dir.join("modules.json"),
        r#"[{"type": "sentence_transformers.models.Pooling"}, {"type": "sentence_transformers.models.Normalize"}]"#,
    )
    .unwrap();
    assert_eq!(head::head_of(&dir, "HIP", &mut problem), Ok(Head::Embedding { normalize: true }));
    std::fs::write(dir.join("modules.json"), r#"[{"type": "sentence_transformers.models.Normalize""#).unwrap();
    assert_eq!(head::head_of(&dir, "HIP", &mut problem), Err(head::Refused::Refused));
    assert!(problem.contains("not valid JSON"));
    std::fs::write(dir.join("modules.json"), r#"{"type": "sentence_transformers.models.Normalize"}"#).unwrap();
    assert_eq!(head::head_of(&dir, "HIP", &mut problem), Err(head::Refused::Refused));
    std::fs::write(dir.join("modules.json"), r#"[{"path": "1_Pooling"}]"#).unwrap();
    assert_eq!(head::head_of(&dir, "HIP", &mut problem), Err(head::Refused::Refused));
    std::fs::write(dir.join("modules.json"), "[]").unwrap();
    std::fs::write(dir.join("1_Pooling/config.json"), "{\"pooling_mode_lasttoken\": tru").unwrap();
    assert_eq!(head::head_of(&dir, "HIP", &mut problem), Err(head::Refused::Refused));
    std::fs::write(
        dir.join("1_Pooling/config.json"),
        r#"{"pooling_mode_mean_tokens": true, "pooling_mode_lasttoken": true}"#,
    )
    .unwrap();
    assert_eq!(head::head_of(&dir, "HIP", &mut problem), Err(head::Refused::Refused));
    assert_eq!(
        problem,
        "1_Pooling/config.json: pooling_mode_mean_tokens is on; qwen3 on HIP pools the last token only"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_1_logitscore_folder_declares_the_reranker_head_before_pooling_and_malformed_is_refused() {
    let dir = temp_dir("reranker");
    let mut problem = String::new();
    std::fs::create_dir_all(dir.join("1_LogitScore")).unwrap();
    std::fs::write(
        dir.join("1_LogitScore/config.json"),
        "{\"true_token_id\": 9693, \"false_token_id\": 2152}",
    )
    .unwrap();
    assert_eq!(
        head::head_of(&dir, "HIP", &mut problem),
        Ok(Head::Rerank(Rerank { yes: 9693, no: 2152 }))
    );
    std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
    std::fs::write(
        dir.join("1_Pooling/config.json"),
        "{\"pooling_mode_lasttoken\": true}",
    )
    .unwrap();
    assert!(matches!(head::head_of(&dir, "HIP", &mut problem), Ok(Head::Rerank(_))));
    for text in [
        "{not json",
        "[9693, 2152]",
        "{\"false_token_id\": 2152}",
        "{\"true_token_id\": 9693}",
        "{\"true_token_id\": \"9693\", \"false_token_id\": 2152}",
        "{\"true_token_id\": 9693.5, \"false_token_id\": 2152}",
        "{\"true_token_id\": -1, \"false_token_id\": 2152}",
        "{\"true_token_id\": 4294967296, \"false_token_id\": 2152}",
        "{\"true_token_id\": 2152, \"false_token_id\": 2152}",
    ] {
        problem.clear();
        std::fs::write(dir.join("1_LogitScore/config.json"), text).unwrap();
        assert_eq!(head::head_of(&dir, "HIP", &mut problem), Err(head::Refused::Refused), "{text}");
        assert!(problem.contains("1_LogitScore/config.json"), "{text}: {problem}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ===== score.zig =====

#[test]
fn head_rows_are_read_once_each_and_a_labels_logit_is_the_f64_dot_of_the_bf16_row_with_its_head_row() {
    let dir = temp_dir("headrows");
    let head_bytes: Vec<u8> = [0x3f80u16, 0xbf80, 0x4000, 0xc000, 0x4040, 0xc040]
        .iter()
        .flat_map(|b| b.to_le_bytes())
        .collect();
    write_safetensors(&dir, &[("lm_head.weight", "BF16", &[3, 2], &head_bytes)]);
    let mut heads = Heads::of(2, 3, "lm_head.weight", &dir);
    let row = [1.5f32, 0.5];
    let mut out = [0.0f64; 2];
    score::label_logits(&mut heads, &row, &[2, 0], &mut out).unwrap();
    assert_eq!(out, [3.0, 1.0]);
    score::label_logits(&mut heads, &row, &[2], &mut out[..1]).unwrap();
    assert_eq!(
        score::label_logits(&mut heads, &row[..1], &[2], &mut out[..1]),
        Err(ScoreError::BadRow)
    );
    assert_eq!(heads.rows.len(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_bad_call_is_refused_before_any_work() {
    let out = [0.0f64; 2];
    score::check(&[1, 2], &[3, 4], &out, false, 8, 10, 10).unwrap();
    assert_eq!(score::check(&[1], &[3, 4], &out, true, 8, 10, 10), Err(Refusal::MassUnsupported));
    assert_eq!(score::check(&[], &[3, 4], &out, false, 8, 10, 10), Err(Refusal::BadPrompt));
    assert_eq!(score::check(&[1, 2, 3], &[3, 4], &out, false, 2, 10, 10), Err(Refusal::BadPrompt));
    assert_eq!(score::check(&[10], &[3, 4], &out, false, 8, 10, 10), Err(Refusal::BadPrompt));
    assert_eq!(score::check(&[1], &[], &out[..0], false, 8, 10, 10), Err(Refusal::BadLabels));
    assert_eq!(score::check(&[1], &[3, 10], &out, false, 8, 10, 10), Err(Refusal::BadLabels));
    assert_eq!(score::check(&[1], &[3], &out, false, 8, 10, 10), Err(Refusal::BadLabels));
}

#[test]
fn a_decisions_runs_at_most_most_prompts_and_the_windows_tokens_each() {
    let lengths = vec![1usize; 129];
    assert_eq!(score::pack(&lengths[..128], 0, 2048, 128).unwrap(), vec![128]);
    assert_eq!(score::pack(&lengths, 0, 2048, 128).unwrap(), vec![128, 129]);
    assert_eq!(score::pack(&[1000, 1048, 1], 0, 2048, 128).unwrap(), vec![2, 3]);
    assert_eq!(score::pack(&[1000, 1049], 0, 2048, 128).unwrap(), vec![1, 2]);
    assert_eq!(score::pack(&[], 0, 2048, 128).unwrap(), Vec::<usize>::new());
    assert_eq!(score::pack(&[5, 2049], 0, 2048, 128), Err(Refusal::BadPrompt));
    assert_eq!(score::pack(&[5, 0], 0, 2048, 128), Err(Refusal::BadPrompt));
}

#[test]
fn a_decisions_runs_with_a_trunk_the_trunk_counts_once_a_run() {
    assert_eq!(score::pack(&[3, 3, 3], 4, 10, 128).unwrap(), vec![2, 3]);
    let ones = vec![1usize; 129];
    assert_eq!(score::pack(&ones, 10, 2048, 128).unwrap(), vec![128, 129]);
    assert_eq!(score::pack(&[6], 4, 10, 128).unwrap(), vec![1]);
    assert_eq!(score::pack(&[3, 7], 4, 10, 128), Err(Refusal::BadPrompt));
}

#[test]
fn a_bad_decision_is_refused_before_any_work() {
    let out = [0.0f64; 3];
    let two: [&[u32]; 2] = [&[2], &[3, 4]];
    score::check_decision(&[1], &two, &[2, 1], &[5, 6, 7], &out, 8, 10, 10).unwrap();
    assert_eq!(score::check_decision(&[1], &two, &[3], &[5, 6, 7], &out, 8, 10, 10), Err(Refusal::BadLabels));
    assert_eq!(score::check_decision(&[1], &[], &[], &[], &out[..0], 8, 10, 10), Err(Refusal::BadLabels));
    assert_eq!(
        score::check_decision(&[1], &[&[2], &[]], &[2, 1], &[5, 6, 7], &out, 8, 10, 10),
        Err(Refusal::BadPrompt)
    );
    assert_eq!(
        score::check_decision(&[1, 1, 1], &two, &[2, 1], &[5, 6, 7], &out, 4, 10, 10),
        Err(Refusal::BadPrompt)
    );
    assert_eq!(
        score::check_decision(&[1], &[&[2], &[10]], &[2, 1], &[5, 6, 7], &out, 8, 10, 10),
        Err(Refusal::BadPrompt)
    );
    assert_eq!(
        score::check_decision(&[10], &two, &[2, 1], &[5, 6, 7], &out, 8, 10, 10),
        Err(Refusal::BadPrompt)
    );
    assert_eq!(
        score::check_decision(&[1], &two, &[2, 0], &[5, 6], &out[..2], 8, 10, 10),
        Err(Refusal::BadLabels)
    );
    assert_eq!(
        score::check_decision(&[1], &two, &[2, 1], &[5, 6, 10], &out, 8, 10, 10),
        Err(Refusal::BadLabels)
    );
    assert_eq!(
        score::check_decision(&[1], &two, &[2, 1], &[5, 6, 7], &out[..2], 8, 10, 10),
        Err(Refusal::BadLabels)
    );
    let all = [Refusal::MassUnsupported, Refusal::BadPrompt, Refusal::BadLabels];
    for i in 0..all.len() {
        for j in i + 1..all.len() {
            assert_ne!(score::problem_of(all[i]), score::problem_of(all[j]));
        }
    }
}

struct FakeRunner {
    hidden: usize,
    runs: usize,
    want: &'static [(&'static [u32], u32, &'static [u32])],
}

impl score::Runner for FakeRunner {
    fn hidden(&self) -> usize {
        self.hidden
    }
    fn run(&mut self, tokens: &[u32], trunk: u32, ends: &[u32], out: &mut [f32]) -> Result<(), ScoreError> {
        let (w_tokens, w_trunk, w_ends) = self.want[self.runs];
        self.runs += 1;
        assert_eq!(w_tokens, tokens);
        assert_eq!(w_trunk, trunk);
        assert_eq!(w_ends, ends);
        let trunk_sum: f32 = tokens[..trunk as usize].iter().map(|&t| t as f32).sum();
        let mut begin = trunk as usize;
        for (i, &e) in ends.iter().enumerate() {
            let mut sum = trunk_sum;
            for &t in &tokens[begin..e as usize] {
                sum += t as f32;
            }
            out[2 * i] = (trunk as usize + e as usize - begin) as f32;
            out[2 * i + 1] = sum;
            begin = e as usize;
        }
        Ok(())
    }
}

struct FakeHeads {
    hidden: usize,
    store: Vec<[f32; 2]>,
}

impl RowSource for FakeHeads {
    fn hidden(&self) -> usize {
        self.hidden
    }
    fn row(&mut self, id: u32) -> Result<Vec<f32>, ScoreError> {
        let r = [id as f32, 1.0];
        self.store[id as usize] = r;
        Ok(r.to_vec())
    }
}

#[test]
fn a_packed_decision_gives_each_branchs_labels_the_logits_of_its_own_whole_prompt_across_several_runs() {
    let mut runner = FakeRunner {
        hidden: 2,
        runs: 0,
        want: &[
            (&[1, 2, 3, 4, 5], 2, &[3, 5]),
            (&[1, 2, 6, 7, 8, 9], 2, &[3, 6]),
            (&[1, 2, 10], 2, &[3]),
        ],
    };
    let mut heads = FakeHeads {
        hidden: 2,
        store: vec![[0.0; 2]; 16],
    };
    let trunk = [1u32, 2];
    let branches: [&[u32]; 5] = [&[3], &[4, 5], &[6], &[7, 8, 9], &[10]];
    let counts = [2usize, 1, 2, 1, 2];
    let labels = [2u32, 3, 4, 5, 6, 7, 8, 9];
    let mut logits = [0.0f64; 8];
    score::decide_packed(
        &mut runner,
        &mut heads,
        &trunk,
        &branches,
        &counts,
        &labels,
        &mut logits,
        7,
        2,
    )
    .unwrap();
    assert_eq!(runner.runs, 3);
    let mut at = 0usize;
    for (b, &n) in branches.iter().zip(&counts) {
        let mut sum = 3.0f64;
        for &t in *b {
            sum += f64::from(t);
        }
        let len = (trunk.len() + b.len()) as f64;
        for (&l, &got) in labels[at..][..n].iter().zip(logits[at..][..n].iter()) {
            assert_eq!(len * f64::from(l) + sum, got);
        }
        at += n;
    }
}

// ===== checks.zig =====

#[test]
fn qwen3_embedding_references_inputs_other_than_the_pinned_ones_are_refused() {
    let pin = [InputPin {
        tokens: 2,
        text: "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb",
        ids: "34fb5c825de7ca4aea6e712f19d439c1da0c92c37b423936c5f618545ca4fa1f",
    }];
    let parse = |body: &str| serde_json::from_str::<Value>(body).unwrap();
    checks::check_inputs(&parse(r#"{"texts": ["a"], "ids": [[1, 2]]}"#), &pin).unwrap();
    for body in [
        r#"{"texts": ["b"], "ids": [[1, 2]]}"#,
        r#"{"texts": ["a"], "ids": [[1, 3]]}"#,
        r#"{"texts": ["a"], "ids": [[1]]}"#,
        r#"{"texts": ["a", "a"], "ids": [[1, 2], [1, 2]]}"#,
        r#"{"texts": ["a"], "ids": [[1, -2]]}"#,
        r#"{"texts": ["a"]}"#,
    ] {
        assert!(checks::check_inputs(&parse(body), &pin).is_err(), "{body}");
    }
    assert_eq!(checks::EMBED_INPUTS.len(), 9);
}

#[test]
fn qwen3_embedding_references_a_bar_of_other_inputs_unpinned_or_nonfinite_vector_is_refused() {
    let good = r#"{"dtype": "float32", "pins": {"repo": "Qwen/Qwen3-Embedding-8B",
 "revision": "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af", "transformers": "5.22.1",
 "transformers_tree": "b08cead6d1b841ef9723106a81a92ec37d67aff3e43a198e56b7dc76538d377b",
 "checkpoint": {"config.json": "dcccf7c7890c8debc4af8dace8d6acd8dd50bd56d50d4d8b60529381ba3de3d7"},
 "weights": {"model-00001-of-00004.safetensors": "99b343597fe840706146144699a8b9188dd3387e43eb61faf0231b70b249d451"},
 "library": {"models/qwen3/modeling_qwen3.py": "63a6213c15d6fb04e58a1c64fd05a4cdfb49476443fbeef524f0e0486043824b"}},
 "texts": ["a"], "ids": [[1, 2]], "vectors": [[0.6, 0.8]]}"#;
    let parse = |s: &str| serde_json::from_str::<Value>(s).unwrap();
    let reference = parse(good);
    let bar_text = good.replace("float32", "bfloat16");
    checks::check_references(&reference, &parse(&bar_text)).unwrap();
    let bad = [
        ("[[1, 2]]", "[[1, 3]]"),
        ("\"texts\": [\"a\"]", "\"texts\": [\"b\"]"),
        ("1d8ad4ca9b3dd8059ad90a75d4983776a23d44af", "0000000000000000000000000000000000000000"),
        ("[[0.6, 0.8]]", "[[0.0, 0.0]]"),
        ("99b343597fe840706146144699a8b9188dd3387e43eb61faf0231b70b249d451", "00b343597fe840706146144699a8b9188dd3387e43eb61faf0231b70b249d451"),
        ("\"weights\": {\"model-00001-of-00004.safetensors\": \"99b343597fe840706146144699a8b9188dd3387e43eb61faf0231b70b249d451\"},", ""),
        ("\"transformers\": \"5.22.1\"", "\"transformers\": \"5.22.0\""),
    ];
    for (from, to) in bad {
        let other = bar_text.replace(from, to);
        assert!(checks::check_references(&reference, &parse(&other)).is_err(), "{from}");
    }
}

#[test]
fn qwen3_embedding_references_pins_that_do_not_hash_to_checkpoint_files_are_refused() {
    let dir = temp_dir("pins");
    std::fs::write(dir.join("s.safetensors"), "weights").unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), "{\"weight_map\": {\"x\": \"s.safetensors\"}}").unwrap();
    let shard = checks::file_sha256(&dir.join("s.safetensors")).unwrap();
    let index = checks::file_sha256(&dir.join("model.safetensors.index.json")).unwrap();
    let good = format!(
        "{{\"checkpoint\": {{\"model.safetensors.index.json\": \"{index}\"}}, \"weights\": {{\"s.safetensors\": \"{shard}\"}}}}"
    );
    let parse = |s: &str| serde_json::from_str::<Value>(s).unwrap();
    checks::check_files(&dir, &parse(&good)).unwrap();
    let wrong = good.replace(&shard, &"0".repeat(64));
    assert!(checks::check_files(&dir, &parse(&wrong)).is_err());
    let unpinned = format!(
        "{{\"checkpoint\": {{\"model.safetensors.index.json\": \"{index}\"}}, \"weights\": {{}}}}"
    );
    assert!(checks::check_files(&dir, &parse(&unpinned)).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qwen3_embedding_gpu_test_batches_inputs_as_the_oracles_check_does() {
    assert_eq!(checks::group_ends(&[3, 5, 9, 1], 9).unwrap(), vec![2, 3, 4]);
    assert_eq!(checks::group_ends(&[4, 2, 2], 4).unwrap(), vec![1, 3]);
    assert_eq!(checks::group_ends(&[10], 9), Err(CheckError::InputPastWindow));
}

#[test]
fn qwen3_embedding_gate_bf16_bars_distance_rounds_up_to_two_digits() {
    for (x, want) in [
        (1.572e-4, 1.6e-4),
        (1.624e-4, 1.7e-4),
        (1.884e-4, 1.9e-4),
        (1.6e-4, 1.6e-4),
        (0.1099, 0.11),
        (9.96e-5, 1.0e-4),
    ] {
        let got = checks::round_up(x);
        assert!((got - want).abs() / want.abs() < 1e-12, "{x}: {got} vs {want}");
        assert!(got >= x);
    }
    let mut tens = 100.0f64;
    while tens <= 1e9 {
        for d in 10..100 {
            let x = f64::from(d) / tens;
            assert_eq!(checks::round_up(x), x);
            let next = f64::from_bits(x.to_bits() + 1);
            assert_eq!(checks::round_up(next), f64::from(d + 1) / tens);
        }
        tens *= 10.0;
    }
}

// ===== names.zig =====

#[test]
fn the_rerankers_model_prefix_is_found_embeddings_bare_names_are_not_and_lm_head_rows_read_as_fp32() {
    let dir = temp_dir("names");
    let head: Vec<u8> = [0x3f80u16, 0xbf80, 0x4000, 0xc000, 0x4040, 0xc040]
        .iter()
        .flat_map(|b| b.to_le_bytes())
        .collect();
    let embed = [0u8; 12];
    for prefixed in [true, false] {
        let embed_name = if prefixed { "model.embed_tokens.weight" } else { "embed_tokens.weight" };
        write_safetensors(
            &dir,
            &[
                (embed_name, "BF16", &[3, 2], &embed),
                ("lm_head.weight", "BF16", &[3, 2], &head),
            ],
        );
        let entries = names::entries_of(&dir).unwrap();
        let scope = names::scope_of(&entries);
        assert_eq!(scope, if prefixed { "model." } else { "" });
        assert_eq!(names::read_rows(&dir, "lm_head.weight", &[2, 0]).unwrap(), vec![3.0, -3.0, 1.0, -1.0]);
        assert_eq!(
            names::read_rows(&dir, "lm_head.weight", &[3]),
            Err(names::Error::UnexpectedTensor)
        );
        let tied = names::read_rows(&dir, &names::head_key(true, scope), &[1]).unwrap();
        assert_eq!(tied, vec![0.0, 0.0]);
        assert_eq!(names::head_key(false, scope), "lm_head.weight");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Mirrors `cuda/native.zig:113` — a reranker's labels must both be rows of
/// the vocabulary.
#[test]
fn a_rerankers_labels_must_both_be_rows_of_the_vocabulary() {
    assert!(!head::label_outside(Rerank { yes: 9693, no: 2152 }, 151669));
    assert!(!head::label_outside(Rerank { yes: 0, no: 2 }, 3));
    assert!(head::label_outside(Rerank { yes: 3, no: 0 }, 3));
    assert!(head::label_outside(Rerank { yes: 0, no: 3 }, 3));
}
