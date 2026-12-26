//! A prompt's progress on a chat or completions stream (`return_progress`): a
//! chunk with no choices.
//!
//! Port of `zig/src/server/prompt_progress.zig` (27 lines) and the wire shape
//! its tests pin.

use serde_json::{Map, Value};
use tensorfold_engine::Progress;

/// `chunk` with an empty `choices` and `tensorfold.progress`, as the usage
/// chunk has its `usage`.
///
/// Upstream: `prompt_progress.zig:8  pub fn put`.
pub fn put(chunk: &mut Map<String, Value>, p: &Progress) {
    let counts = serde_json::json!({
        "done": p.done,
        "total": p.total,
        "cached": p.cached,
    });
    chunk.insert("choices".into(), Value::Array(Vec::new()));
    chunk.insert(
        "tensorfold".into(),
        serde_json::json!({"progress": counts}),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `prompt_progress.zig:19  test "prompt progress: a chunk's
    /// choices give way to an empty list and its counts go under tensorfold.progress"`.
    #[test]
    fn prompt_progress_a_chunks_choices_give_way_to_an_empty_list_and_its_counts_go_under_tensorfold_progress() {
        let mut chunk: Map<String, Value> = serde_json::from_str(
            r#"{"id":"c","object":"chat.completion.chunk","choices":[{"index":0}]}"#,
        )
        .unwrap();
        put(
            &mut chunk,
            &Progress {
                done: 512,
                total: 2048,
                cached: 256,
            },
        );
        let value = Value::Object(chunk);
        assert_eq!(
            value,
            serde_json::json!({
                "id": "c",
                "object": "chat.completion.chunk",
                "choices": [],
                "tensorfold": {"progress": {"done": 512, "total": 2048, "cached": 256}},
            })
        );
    }
}
