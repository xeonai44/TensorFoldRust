//! The stream path's whole-text steps alone, each timed on the same reply text
//! at several reply lengths.
//!
//! Port of `zig/src/server/stream_scan_stages.zig` (131 lines, 1 test).
//!
//! Gaps: `tool_minimax.zig` and `kimi_reply.zig` are not ported yet. The
//! MiniMax stage runs the upstream early-out path (no MiniMax markup in the
//! benchmark text) and returns an explicit error if given MiniMax markup; the
//! Kimi stage reports zero reasoning for control-free prose and an explicit
//! error if Kimi XTML controls appear. Neither fakes a parser.

use crate::logprob_parts::{close_where, split_thinking_at, Close};
use crate::reply_text::{held_back, hide_into, Stops, THINK_MARKERS};
use crate::stream_scan_text::{self as scan, Text};
use crate::tool_lfm2;
use serde_json::Value;
use std::hint::black_box;
use std::time::Instant;

/// The tools every stage measures against. Upstream: `stream_scan_stages.zig:15  const tools_json`.
pub const TOOLS_JSON: &str =
    "[{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\"}}}]";

const MINIMAX_OPEN: &str = "]<]minimax[>[";

/// One step's arguments at one reply length: the text and tokens a chunk's
/// commit hands it. Upstream: `stream_scan_stages.zig:18  const At`.
pub struct At<'a> {
    pub text: &'a str,
    pub ids: &'a [u32],
    pub close: usize,
    pub answer: &'a str,
    pub model: &'a Text,
    pub kimi: &'a Text,
    pub kimi_ids: &'a [u32],
    pub tools: &'a [Value],
}

/// One timed step. Upstream: `stream_scan_stages.zig:29  const Step`.
#[derive(Clone, Copy)]
pub struct Step {
    pub name: &'static str,
    pub site: &'static str,
    pub run: fn(&At<'_>) -> Result<(), String>,
}

/// Close token scan over the reply's tokens. Upstream: `stream_scan_stages.zig:31  fn closePending`.
pub fn close_pending(at: &At<'_>) -> Result<(), String> {
    black_box(close_where(
        |ids| at.model.decode(ids),
        at.ids,
        Some(scan::THINK_END),
        0,
    ));
    Ok(())
}

/// MiniMax block rewrite; unported, no-op for text without MiniMax markup.
/// Upstream: `stream_scan_stages.zig:34  fn minimaxDsml`.
pub fn minimax_dsml(text: &str, tools: &[Value]) -> Result<String, String> {
    if !tools.is_empty() && text.contains(MINIMAX_OPEN) {
        return Err("MiniMax DSML rewrite is not ported yet (tool_minimax.zig gap)".into());
    }
    Ok(text.to_string())
}

fn step_minimax_dsml(at: &At<'_>) -> Result<(), String> {
    black_box(minimax_dsml(at.text, at.tools)?.len());
    Ok(())
}

/// Think split with openers, pending close. Upstream: `stream_scan_stages.zig:37  fn splitPending`.
pub fn split_pending(at: &At<'_>) -> Result<(), String> {
    black_box(
        split_thinking_at(at.text, false, THINK_MARKERS, Close::Pending, None)
            .reasoning
            .len(),
    );
    Ok(())
}

/// One stop string's visible text. Upstream: `stream_scan_stages.zig:40  fn stopVisible`.
pub fn stop_visible(at: &At<'_>) -> Result<(), String> {
    let stops = Stops {
        strings: &["END OF ANSWER"],
    };
    black_box(stops.visible(at.text, true).len());
    Ok(())
}

/// Kimi re-parse; unported, returns zero reasoning for control-free prose.
/// Upstream: `stream_scan_stages.zig:44  fn kimiParse`.
pub fn kimi_parse(at: &At<'_>) -> Result<usize, String> {
    let decoded = at.kimi.decode(at.kimi_ids);
    if decoded.contains("<|") {
        return Err("Kimi XTML parse is not ported yet (kimi_reply.zig gap)".into());
    }
    Ok(0)
}

fn step_kimi_parse(at: &At<'_>) -> Result<(), String> {
    black_box(kimi_parse(at)?);
    Ok(())
}

/// Close token offset after MiniMax rewrites before it.
/// Upstream: `stream_scan_stages.zig:47  fn closeRewrite`.
pub fn close_rewrite(at: &At<'_>) -> Result<Close, String> {
    match Close::Token(at.close) {
        Close::Token(off) if off <= at.text.len() && at.text[..off].contains(MINIMAX_OPEN) => {
            Ok(Close::Token(minimax_dsml(&at.text[..off], at.tools)?.len()))
        }
        other => Ok(other),
    }
}

/// Think split at the close token. Upstream: `stream_scan_stages.zig:50  fn splitToken`.
pub fn split_token(at: &At<'_>) -> Result<(), String> {
    black_box(
        split_thinking_at(
            at.text,
            false,
            THINK_MARKERS,
            Close::Token(at.close),
            None,
        )
        .answer
        .len(),
    );
    Ok(())
}

/// LFM2 answer rewrite, hidden tool calls and held-back tail.
/// Upstream: `stream_scan_stages.zig:53  fn answerSteps`.
pub fn answer_steps(at: &At<'_>) -> Result<(), String> {
    let answer = tool_lfm2::dsml(at.answer, at.tools, false);
    let shown = hide_into(&answer, false, true);
    black_box(held_back(&shown, true).len());
    Ok(())
}

/// Responses item copy. Upstream: `stream_scan_stages.zig:59  fn itemCopy`.
pub fn item_copy(at: &At<'_>) -> Result<(), String> {
    black_box(at.text.len() + " delta".len());
    Ok(())
}

/// Reasoning-phase steps (close token not yet written), then content-phase
/// steps (written, prose after it). Upstream: `stream_scan_stages.zig:64  const reasoning_steps`.
pub const REASONING_STEPS: [Step; 6] = [
    Step {
        name: "close token scan",
        site: "chat_generation.zig:114 -> reply_text.zig:100",
        run: close_pending,
    },
    Step {
        name: "MiniMax block search",
        site: "chat_generation.zig:111 -> tool_minimax.zig:17",
        run: step_minimax_dsml,
    },
    Step {
        name: "think split, openers",
        site: "chat_generation.zig:116 -> reply_text.zig:176",
        run: split_pending,
    },
    Step {
        name: "stop strings (one)",
        site: "chat_generation.zig:110 -> reply_text.zig:387",
        run: stop_visible,
    },
    Step {
        name: "Kimi re-parse",
        site: "chat_generation.zig:109 -> chat_kimi.zig:20 -> kimi_reply.zig:179",
        run: step_kimi_parse,
    },
    Step {
        name: "Responses item copy",
        site: "responses.zig:355",
        run: item_copy,
    },
];

/// Content-phase steps. Upstream: `stream_scan_stages.zig:72  const content_steps`.
pub const CONTENT_STEPS: [Step; 4] = [
    Step {
        name: "MiniMax block search",
        site: "chat_generation.zig:111 -> tool_minimax.zig:17",
        run: step_minimax_dsml,
    },
    Step {
        name: "MiniMax close rewrite",
        site: "chat_generation.zig:115 -> tool_minimax.zig:34",
        run: close_rewrite_step,
    },
    Step {
        name: "think split at token",
        site: "chat_generation.zig:116 -> reply_text.zig:165",
        run: split_token,
    },
    Step {
        name: "answer: lfm2, hide, held",
        site: "chat_generation.zig:124-126",
        run: answer_steps,
    },
];

fn close_rewrite_step(at: &At<'_>) -> Result<(), String> {
    black_box(close_rewrite(at)?);
    Ok(())
}

/// The median of `reps` runs of `step`, in microseconds; each run gets its own
/// allocation state. Upstream: `stream_scan_stages.zig:80  fn median`.
pub fn median(step: Step, at: &At<'_>, reps: usize) -> Result<f64, String> {
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let start = Instant::now();
        (step.run)(at)?;
        times.push(start.elapsed().as_nanos() as i64);
    }
    times.sort_unstable();
    Ok(times[reps / 2] as f64 / 1e3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// Upstream: `stream_scan_stages.zig:94  test "stream scan bench: each whole-text step's time at 1k to 30k reply tokens"`.
    #[test]
    fn stream_scan_bench_each_whole_text_steps_time_at_1k_to_30k_reply_tokens() {
        let full = !cfg!(debug_assertions);
        let lengths: &[usize] = if full {
            &[1_000, 5_000, 10_000, 20_000, 30_000]
        } else {
            &[100, 200, 300, 300, 300]
        };
        let top = *lengths.last().expect("lengths are non-empty");
        let plain = Text::plain();
        let k = Text::kimi();
        let r = scan::reply(
            scan::Family::Qwen,
            scan::Shape {
                reasoning: top,
                content: 500,
                value: 10,
            },
            None,
        );
        let kr = scan::reply(
            scan::Family::Kimi,
            scan::Shape {
                reasoning: top,
                content: 500,
                value: 10,
            },
            Some(&k),
        );
        let tools: Vec<Value> =
            serde_json::from_str(TOOLS_JSON).expect("the tools fixture parses");
        let reps = if full { 301 } else { 3 };
        if full {
            println!(
                "whole-text steps, median of {reps} runs, us (reasoning phase at N reply tokens; content phase 250 prose tokens after N)"
            );
        }
        let all: Vec<Step> = REASONING_STEPS
            .iter()
            .chain(CONTENT_STEPS.iter())
            .copied()
            .collect();
        for (i, step) in all.iter().enumerate() {
            let content = i >= REASONING_STEPS.len();
            if full {
                print!("  {:<26}", step.name);
            }
            for &n in lengths {
                let end = if content { r.content_from + 250 } else { n };
                let ids: Vec<u32> = if content {
                    let mut v = Vec::with_capacity(n + end.saturating_sub(top));
                    v.extend_from_slice(&r.ids[..n]);
                    v.extend_from_slice(&r.ids[top..end]);
                    v
                } else {
                    r.ids[..n].to_vec()
                };
                let text = plain.decode(&ids);
                let close = r.reasoning_ends[n - 1];
                let answer = if content {
                    text[close + scan::THINK_END_TEXT.len()..]
                        .trim_start_matches('\n')
                        .to_string()
                } else {
                    String::new()
                };
                let at = At {
                    text: &text,
                    ids: &ids,
                    close,
                    answer: &answer,
                    model: &plain,
                    kimi: &k,
                    kimi_ids: &kr.ids[..n],
                    tools: &tools,
                };
                let us = median(*step, &at, reps).expect("the stage runs");
                assert!(us.is_finite());
                if full {
                    print!(" {us:>8.2}");
                }
            }
            if full {
                println!("   {}", step.site);
            }
        }
    }
}
