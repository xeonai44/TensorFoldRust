//! Logprob entries attached to the Responses items whose text they spell,
//! after the entries those items already carry.
//!
//! Port of `zig/src/server/response_logprobs.zig` (38 lines; `Added` `:8`,
//! `attach` `:11`, `spelled` `:34`).
//!
//! Labelled adaptations: upstream's `*json.Object` pointers become item
//! indices with the rows cloned out of the JSON tree (`Added { item, rows }`)
//! and [`carry`] appends them to the item's text part (`content[0].logprobs`,
//! the owner this module's two groups name); malformed items missing `type`,
//! `content[0]` or `text` are skipped instead of trapping. The Responses call
//! groups that target the function-call item itself are the caller's, as
//! upstream (`responses.zig:415-435`).

use serde_json::Value;

/// New entries for one item: the item's index and the rows filling its text
/// part. Upstream: `Added` (`response_logprobs.zig:8`).
#[derive(Clone, Debug, PartialEq)]
pub struct Added {
    pub item: usize,
    pub rows: Vec<Value>,
}

/// Reasoning and prose entries to the items of their kind in order, each
/// filled up to its text before the next. Upstream: `attach`
/// (`response_logprobs.zig:11`).
pub fn attach(
    items: &[Value],
    rows: &Value,
    skip_reasoning: bool,
    skip_content: bool,
) -> Vec<Added> {
    let mut out = Vec::new();
    for (kind, field, skip) in [
        ("reasoning", "reasoning_content", skip_reasoning),
        ("message", "content", skip_content),
    ] {
        if skip {
            continue;
        }
        let Some(all) = rows.get(field).and_then(Value::as_array) else {
            continue;
        };
        fn type_of(item: &Value) -> Option<&str> {
            item.get("type").and_then(Value::as_str)
        }
        let last = items
            .iter()
            .enumerate()
            .filter(|(_, item)| type_of(item) == Some(kind))
            .map(|(i, _)| i)
            .next_back();
        let Some(last) = last else {
            continue;
        };
        let mut at: usize = 0;
        for (i, item) in items.iter().enumerate() {
            if at == all.len() {
                break;
            }
            if type_of(item) != Some(kind) {
                continue;
            }
            let Some(part) = item
                .get("content")
                .and_then(Value::as_array)
                .and_then(|parts| parts.first())
            else {
                continue;
            };
            let Some(size) = part.get("text").and_then(Value::as_str).map(str::len) else {
                continue;
            };
            let existing = part
                .get("logprobs")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut used = spelled(existing);
            let start = at;
            // the last item takes any entries past the text, so none is lost
            while at < all.len() && (used < size || i == last) {
                used += spelled(&all[at..at + 1]);
                at += 1;
            }
            if at > start {
                out.push(Added {
                    item: i,
                    rows: all[start..at].to_vec(),
                });
            }
        }
    }
    out
}

/// Append one attached group to its item's text part, creating the
/// `logprobs` array when the part carried none (upstream's `carry`).
pub fn carry(items: &mut [Value], added: &Added) {
    let Some(part) = items
        .get_mut(added.item)
        .and_then(|item| item.get_mut("content"))
        .and_then(Value::as_array_mut)
        .and_then(|parts| parts.first_mut())
    else {
        return;
    };
    let Some(object) = part.as_object_mut() else {
        return;
    };
    match object.get_mut("logprobs") {
        Some(Value::Array(existing)) => existing.extend(added.rows.iter().cloned()),
        Some(slot) => {
            let mut list = vec![slot.clone()];
            list.extend(added.rows.iter().cloned());
            *slot = Value::Array(list);
        }
        None => {
            object.insert("logprobs".into(), Value::Array(added.rows.clone()));
        }
    }
}

fn spelled(entries: &[Value]) -> usize {
    let mut n: usize = 0;
    for entry in entries {
        n += entry
            .get("bytes")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn entry(text: &str) -> Value {
        json!({"bytes": text.as_bytes(), "token": text})
    }

    #[test]
    fn reasoning_and_prose_fill_in_order_up_to_each_text_and_last_takes_excess() {
        let items = vec![
            json!({"type": "reasoning", "content": [{"type": "reasoning_text", "text": "abc"}]}),
            json!({"type": "message", "content": [{"type": "output_text", "text": "de"}]}),
            json!({"type": "message", "content": [{"type": "output_text", "text": "f"}]}),
        ];
        let rows = json!({
            "reasoning_content": [entry("a"), entry("bc"), entry("tail")],
            "content": [entry("d"), entry("ef"), entry("extra")],
        });
        let added = attach(&items, &rows, false, false);
        assert_eq!(added.len(), 3);
        assert_eq!(added[0].item, 0);
        assert_eq!(added[0].rows, vec![entry("a"), entry("bc"), entry("tail")]);
        assert_eq!(added[1].item, 1);
        assert_eq!(added[1].rows, vec![entry("d"), entry("ef")]);
        // the last message takes the entries past the text, so none is lost
        assert_eq!(added[2].item, 2);
        assert_eq!(added[2].rows, vec![entry("extra")]);
    }

    #[test]
    fn existing_logprobs_count_toward_the_text_and_skip_flags_leave_groups_out() {
        let items = vec![
            json!({"type": "reasoning", "content": [{"type": "reasoning_text", "text": "abc",
                "logprobs": [entry("a")]}]}),
            json!({"type": "message", "content": [{"type": "output_text", "text": "xy",
                "logprobs": [entry("x")]}]}),
        ];
        let rows = json!({
            "reasoning_content": [entry("bc")],
            "content": [entry("y"), entry("z")],
        });
        let added = attach(&items, &rows, false, false);
        assert_eq!(added.len(), 2);
        assert_eq!(added[0].rows, vec![entry("bc")]);
        assert_eq!(added[1].rows, vec![entry("y"), entry("z")]);
        assert!(attach(&items, &rows, true, true).is_empty());
        assert_eq!(attach(&items, &rows, true, false).len(), 1);
        assert_eq!(attach(&items, &rows, false, true).len(), 1);
        // malformed items and missing groups are skipped, not trapped
        let malformed = vec![json!({"type": "message"}), json!({"content": []})];
        assert!(attach(&malformed, &rows, false, false).is_empty());
        assert!(attach(&items, &json!({}), false, false).is_empty());
    }

    #[test]
    fn carry_appends_rows_to_the_text_part_logprobs_array() {
        let mut items =
            vec![json!({"type": "message", "content": [{"type": "output_text", "text": "ab"}]})];
        let rows = json!({"content": [entry("a"), entry("b")]});
        let added = attach(&items, &rows, false, false);
        assert_eq!(added.len(), 1);
        for one in &added {
            carry(&mut items, one);
        }
        assert_eq!(
            items[0]["content"][0]["logprobs"],
            json!([entry("a"), entry("b")])
        );
        // carrying a second time appends after the existing entries
        carry(&mut items, &added[0]);
        assert_eq!(
            items[0]["content"][0]["logprobs"].as_array().unwrap().len(),
            4
        );
    }
}
