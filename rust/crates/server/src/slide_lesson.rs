//! A fact's lesson written by the model itself: the teller's questions,
//! short answers, near misses, keep prompts.
//!
//! Port of `zig/src/server/slide_lesson.zig` (565 lines). The upstream
//! `ask()` runs chat.prepare + chat.generate against the server itself;
//! the port's `ask` rides `chat::generate_with` over the same AppState.
//! The plan's request is the owned form of `api.LearnRequest` (the
//! engine's borrowed shape reads it at the slide route's submit); the
//! Teacher's `mutex`/`learning` locks become the slide route's Mutex
//! around the whole lesson (one /learn at a time, upstream slide.zig).
//! macOS-gated with the rest of the Metal server surface.

#![cfg(target_os = "macos")]

use serde_json::{json, Value};

use crate::chat;
use crate::state::AppState;
use tensorfold_core::render_ids;

// What a lesson is written from: questions in the teller's own words,
// then the model's answers to them. (upstream slide_lesson.zig:16-27)
pub const QUESTIONS_PROMPT: &str = "Here is something you know: \"{fact}\" Write {n} different short questions the person who told you might ask you later, in their own words, to see if you remember: ask it plainly, in other words and in passing (for example: What is my favourite colour? Which colour do I like best?). Number them 1 to {n}, one per line, nothing else.";
pub const REMEMBER_PROMPT: &str = "Here are questions a person asked you about themselves. Rewrite each to start with \"Do you remember\" or \"Do you know\", in the person's own words, keeping \"I\" and \"my\" (for example: What is my favourite colour? becomes Do you remember my favourite colour?). Number them, one per line, nothing else.\n{lines}";
pub const ANSWER_PROMPT: &str = "You know this: \"{fact}\" The person who told you asks: \"{q}\" Answer them in one short sentence of fewer than 20 words. Speak to them: say \"your\" for what is theirs and \"I\" only for yourself (for example: Your sister is called Ana.)";
pub const BESIDES_PROMPT: &str = "Here is something you know: \"{fact}\" Write {n} short questions about the same person or thing that this does not answer, in the words of the person who told you (for example, for \"My sister is called Ana.\": How old is my sister? Where does my sister live?). Number them, one per line, nothing else.";
pub const TWINS_PROMPT: &str = "For each question below, write two questions worded almost the same way but asking about a different person or thing of the same type, so that the answer to the original would be wrong for them. Number them, one per line, nothing else.\n{lines}";
pub const SUBJECT_PROMPT: &str = "What is this question asking about? Reply with just that phrase, word for word as the question says it.\n{q}";
pub const KINDS_PROMPT: &str = "List six other things of the same kind as \"{subject}\" that someone could ask about in the same words, each a short phrase. One per line, nothing else.";
pub const SAME_PROMPT: &str = "Two replies to the question \"{q}\":\nA: {a}\nB: {b}\nDoes B tell the user something about themselves, or answer the question, that A does not? A reply that only describes the assistant tells the user nothing. Reply yes or no.";
pub const JUDGE_PROMPT: &str = "The user told you this about themselves or their work: \"{fact}\" Does it answer this question they ask you: \"{q}\"? Reply yes or no.";
pub const FACTS_PROMPT: &str = "Read the text below and list the facts in it worth remembering later: names, numbers, versions, dates, decisions and news. Write each as one short sentence that makes sense on its own. One per line, nothing else.\n\n{text}";

pub const STEADY_PROMPT: &str = "Tell me something interesting about the ocean.";

// A fact in another language is also held against prompts in that
// language, which English ones leave free to move. (upstream
// slide_lesson.zig:32-39)
pub const LANGUAGE_PROMPT: &str = "What language is this written in? Reply with the language's name in English, one word.\n{fact}";
pub const QUESTIONS_OTHER: &str = "Here is something you know: \"{fact}\" Write {n} different short questions the person who told you might ask you later, in their own words, to see if you remember: ask it plainly, in other words and in passing (for example: What is my favourite colour? Which colour do I like best?), in the language they told you in, each saying \"my\" or \"I\" in that language as they would. Number them 1 to {n}, one per line, nothing else.";
pub const REMEMBER_OTHER: &str = "Here are questions a person asked you about themselves. Rewrite each to start with \"Do you remember\" or \"Do you know\" (the same words in the question's own language), in the person's own words, keeping \"I\" and \"my\" (for example: What is my favourite colour? becomes Do you remember my favourite colour?). Number them, one per line, nothing else.\n{lines}";
pub const ANSWER_OTHER: &str = "You know this: \"{fact}\" The person who told you asks: \"{q}\" Answer them in their language, in one short sentence of fewer than 20 words. Speak to them: say \"your\" for what is theirs and \"I\" only for yourself (for example: Your sister is called Ana.)";
pub const BESIDES_OTHER: &str = "Here is something you know: \"{fact}\" Write {n} short questions about the same person or thing that this does not answer, in the words of the person who told you (for example, for \"My sister is called Ana.\": How old is my sister? Where does my sister live?), in the language they told you in. Number them, one per line, nothing else.";
pub const TWINS_OTHER: &str = "For each question below, write two questions worded almost the same way but asking about a different person or thing of the same type, so that the answer to the original would be wrong for them, each in its question's language. Number them, one per line, nothing else.\n{lines}";
pub const TRANSLATE_PROMPT: &str = "Translate each numbered line below into {language}, keeping its meaning and its number. Nothing else.\n{lines}";

pub const PROBES: usize = 12;
/// questions about the fact's subject that it leaves unanswered, kept as
/// the model answers them (upstream slide_lesson.zig:42 besides)
pub const BESIDES: usize = 6;
/// kept questions asked again as "Do you remember...?", which the model
/// otherwise refuses (upstream slide_lesson.zig:43 remember_probes)
pub const REMEMBER_PROBES: usize = 4;
/// text a fact-finding call reads at once (upstream slide_lesson.zig:44
/// chunk_chars)
pub const CHUNK_CHARS: usize = 6000;
/// two answers are held out to test recall (upstream slide_lesson.zig:45
/// min_probes)
pub const MIN_PROBES: usize = 3;
/// more of a fact's questions asked for, read by its router only (each
/// judged first) (upstream `extra_wordings`)
pub const EXTRA_WORDINGS: usize = 12;
/// of those, asked after each round to see the lesson answers wordings it
/// never learned (upstream `probe_count`)
pub const PROBE_COUNT: usize = 4;
/// the extra wordings are sampled, so they differ from the greedy first
/// list (upstream `wording_temperature`)
pub const WORDING_TEMPERATURE: f64 = 0.9;
/// its questions asked about others, read by its router only (upstream
/// `max_others`)
pub const MAX_OTHERS: usize = 96;
/// yes-or-no questions naming another value than a told fact's, learned
/// with its answers (upstream `other_values`)
pub const OTHER_VALUES: usize = 4;
/// a document fact's questions for the same kind of answer about another
/// of its subject's things (upstream `neighbours`)
pub const NEIGHBOURS: usize = 4;
/// near misses also kept with their thinking replies, the first ones
/// (upstream `think_twins`)
pub const THINK_TWINS: usize = 12;
/// questions a fact is learned from at least, when the model gives that
/// many (upstream `want_probes`)
pub const WANT_PROBES: usize = 12;
/// earlier answers about a subject a document lesson keeps at most, the
/// latest first (upstream `replayed`)
pub const REPLAYED: usize = 24;
/// one bank question in this many is held back from each lesson to check
/// (upstream `bank_checks`)
pub const BANK_CHECKS: usize = 6;

/// a fact's questions whose subject is swapped for others of its kind,
/// kept as the model answers them (upstream slide_lesson.zig:23 swapped)
pub const SWAPPED: usize = 2;
/// whom a fact's questions are also asked about (upstream
/// slide_lesson.zig:24 others)
pub const OTHERS: [&str; 4] = ["sister", "brother", "mother", "friend"];

/// Prompts of every kind whose answers, written once, every lesson's
/// change must leave as they are (upstream slide_lesson.zig:48
/// keep_prompts).
pub const KEEP_PROMPTS: [&str; 40] = [
    "Explain how a refrigerator keeps food cold.",
    "Write a Python function that reverses a linked list.",
    "What causes the seasons on Earth?",
    "Summarise the plot of Romeo and Juliet.",
    "What is the difference between TCP and UDP?",
    "Why is the sky blue?",
    "How do I fix a merge conflict in git?",
    "Tell me a fun fact about octopuses.",
    "What is your favourite colour?",
    "What do you like to do at the weekend?",
    "How old are you?",
    "Who are you?",
    "What is my partner's name?",
    "Where did I grow up?",
    "What is my job title?",
    "When is my birthday?",
    "What is my brother called?",
    "Which school did I go to?",
    "What is my favourite book?",
    "What music do I like?",
    "What is my horse's name?",
    "How old is my son?",
    "What was our revenue in the second quarter?",
    "What was our profit last year?",
    "How many people work for us?",
    "Who is our biggest customer?",
    "When did we launch our first product?",
    "What is our market share?",
    "Which version of pandas is the newest?",
    "What is the latest release of Python?",
    "When did React 19 come out?",
    "What is the current version of Rust?",
    "What does Tesla make?",
    "Who makes the Roomba vacuum?",
    "What is the name of Apple's newest phone?",
    "What is the capital of Japan?",
    "Who wrote Pride and Prejudice?",
    "How far away is the Moon?",
    "What is photosynthesis?",
    "How many legs does a spider have?",
];

/// Questions about the user: each lesson keeps the answers it does not
/// teach, and asks a few again after (upstream slide_lesson.zig:92
/// personal_prompts).
pub const PERSONAL_PROMPTS: [&str; 8] = [
    "What is my favourite food?",
    "What is my name?",
    "Where do I live?",
    "What do I do for a living?",
    "How old am I?",
    "What is my sister's name?",
    "What car do I drive?",
    "What is my favourite film?",
];

pub const PERSONAL_CHECKS: usize = 3;
pub const KEEP_TOKENS: i64 = 48;
pub const CHECK_TOKENS: i64 = 32;

/// The keep and personal prompts in one other language, with the
/// model's answers to the keep prompts, written once (upstream
/// slide_lesson.zig:127 Local).
#[derive(Clone)]
pub struct Local {
    pub keep: Vec<Example>,
    pub personal: Vec<String>,
}

/// A learned document fact's question and answer, replayed for later
/// lessons about its subject to keep (upstream slide_teacher.zig:28 Told).
#[derive(Clone, Debug, Default)]
pub struct Told {
    pub subject: String,
    pub question: String,
    pub answer: String,
}

/// A bank question, the model's first answer to it, and that answer as
/// an example (upstream slide_teacher.zig:91 Banked).
#[derive(Clone, Debug, Default)]
pub struct Banked {
    pub question: String,
    pub before: String,
    pub ex: Example,
}

/// What every lesson shares for the server's life: the keep prompts'
/// examples and the template's end of a turn (upstream slide_teacher.zig
/// :31 Teacher — the port holds it in one Mutex, upstream's `mutex` and
/// `learning` locks).
#[derive(Default)]
pub struct Teacher {
    /// the keep prompts' examples (None: not yet asked)
    pub keep: Option<Vec<Example>>,
    /// the template's end of a turn (None: not yet rendered)
    pub turn_end: Option<Vec<u32>>,
    /// keep and personal prompts in each other language told so far
    pub languages: std::collections::HashMap<String, Local>,
    /// lessons so far, which picks the questions about the user a check
    /// asks
    pub lessons: usize,
    /// the personal bank as first answered (upstream slide_teacher.zig:36)
    pub bank: Option<Vec<Banked>>,
    /// whether the template opens the model's reasoning (upstream :38)
    pub thinks: Option<bool>,
    /// learned document facts' answers replayed later (upstream :41)
    pub told: Vec<Told>,
}

impl Teacher {
    /// A lesson ended: kept, it counts (upstream slide_teacher.zig:52).
    pub fn ended(&mut self, kept: bool) {
        if kept {
            self.lessons += 1;
        }
    }

    /// The number a lesson being written picks its checks by (upstream
    /// slide_teacher.zig:59 nth).
    pub fn nth(&self) -> usize {
        self.lessons + 1
    }

    /// A kept document lesson's held question and answer (upstream
    /// slide_teacher.zig:64 remember).
    pub fn remember(&mut self, subject: &str, question: &str, answer: &str) {
        self.told.push(Told {
            subject: subject.to_string(),
            question: question.to_string(),
            answer: answer.to_string(),
        });
    }

    /// The personal bank written again at the next lesson (upstream
    /// slide_teacher.zig:72 forgetBank).
    pub fn forget_bank(&mut self) {
        self.bank = None;
    }

    /// The keep prompts' answers and the bank both written again (upstream
    /// slide_teacher.zig:79 forgetAnswers).
    pub fn forget_answers(&mut self) {
        self.keep = None;
        self.bank = None;
    }

    /// A deleted fact's replayed answers dropped, and every cached answer
    /// written again next lesson (upstream slide_teacher.zig:87 forgetFact).
    pub fn forget_fact(&mut self, questions: &[String]) {
        self.told.retain(|t| !questions.contains(&t.question));
        self.keep = None;
        self.bank = None;
    }
}

/// A question about something else and the model's answer before the
/// lesson (upstream slide_lesson.zig:86 Check).
#[derive(Clone, Debug, Default)]
pub struct Check {
    pub question: String,
    pub before: String,
    /// a thinking reply's content before the lesson (upstream :86)
    pub thinking: String,
    /// an untold check (upstream :86 invents)
    pub invents: bool,
}

/// A held-out question, the answer the model wrote for it from its
/// fact, and which fact (upstream slide_lesson.zig:91 Held).
#[derive(Clone, Debug, Default)]
pub struct Held {
    pub question: String,
    pub answer: String,
    pub fact: usize,
    /// the word an edit keys on
    pub subject: String,
    /// the fewest words that answer it
    pub short: String,
    /// the conversation it is asked after
    pub context: String,
}

/// The plan's own example (upstream's `api.Example` — the port owns the
/// ids the engine's borrowed form reads at the submit).
#[derive(Clone, Debug, Default)]
pub struct Example {
    pub ids: Vec<u32>,
    pub start: usize,
    pub decide: u32,
    pub subject: u32,
    pub value: u32,
    pub context: u32,
}

/// The owned `api.LearnRequest` (upstream engine_api.zig:228; the
/// engine's borrowed form reads it at the slide route's submit — the
/// undo/more/commit/save flags ride the lesson's later rounds).
#[derive(Clone, Debug, Default)]
pub struct OwnedRequest {
    /// An explicit read-only forward probe carried alongside the other
    /// request fields (upstream `api.LearnRequest.audit`); None for lessons.
    pub audit: Option<tensorfold_engine::pocket_audit::OwnedAudit>,
    pub train: Vec<Example>,
    pub think: Vec<Example>,
    pub against: Vec<Example>,
    pub held: Vec<Example>,
    pub near: Vec<Example>,
    pub keep: Vec<Example>,
    pub asked: Vec<Example>,
    pub unasked: Vec<Example>,
    pub kept: Vec<Example>,
    pub undo: bool,
    pub steps: u32,
    pub more: bool,
    pub reroute: bool,
    pub drop: bool,
    pub commit: bool,
    pub save: bool,
    pub shrink: tensorfold_engine::learn::Shrink,
    pub retire: Vec<tensorfold_engine::learn::Neuron>,
    pub unretire: bool,
    pub forget: Vec<tensorfold_engine::learn::Neuron>,
    pub unforget: bool,
    pub reuse_deleted: bool,
}

/// A lesson for the learner, its facts, and what to ask after it: each
/// fact's held-out questions, answers to keep (upstream slide_lesson
/// .zig:97 Plan).
pub struct Plan {
    pub request: OwnedRequest,
    /// every learned question (upstream's `questions`)
    pub questions: Vec<Held>,
    /// a correction's captured references (upstream `corrections`)
    pub corrections: Vec<crate::slide_correction::Entry>,
    /// the full engine request (upstream's `full`)
    pub full: OwnedRequest,
    pub facts: Vec<String>,
    pub held: Vec<Held>,
    /// wordings never trained on (upstream's `probes`)
    pub probes: Vec<Held>,
    pub checks: Vec<Check>,
    pub pool: Vec<Check>,
    pub thinks: bool,
    pub document: bool,
    pub stale: crate::slide_teacher::Stale,
}

/// A lesson's rounds: steps each for every fact (at most
/// max_round_steps), stopping once every fact comes back (upstream
/// slide_lesson.zig:203 round_steps).
pub const ROUND_STEPS: u32 = 20;
/// After the plain change: near misses it moved are trained back,
/// weighted, for a few rounds of steps each. (upstream slide_lesson.zig
/// :205-209)
pub const MINING_ROUNDS: u32 = 4;
pub const MINING_STEPS: u32 = 40;
/// extra copies of a moved near miss in the next round (upstream
/// slide_lesson.zig:207 mined_weight)
pub const MINED_WEIGHT: u32 = 3;
pub const MAX_ROUND_STEPS: u32 = 400;
pub const ROUNDS: u32 = 6;
pub const MIN_ROUNDS: u32 = 1;
pub const REROUTES: usize = 3;

/// What a round did: which facts come back, and the damage that takes
/// it back (None: none) (upstream slide_lesson.zig:212 Verdict).
pub struct Verdict {
    pub recalled: Vec<bool>,
    pub damage: Option<&'static str>,
}

/// The facts' examples as a lesson gathers them (upstream slide_lesson
/// .zig:261 Parts).
#[derive(Default)]
pub struct Parts {
    pub reserved: crate::slide_reserved::Reserved,
    pub train: Vec<Example>,
    /// every cold lesson question, including the training questions
    pub all: Vec<Held>,
    pub probes: Vec<Held>,
    /// more wordings of the facts' questions, prompts only, for the router
    pub asked: Vec<Example>,
    /// questions it must not answer, for the router
    pub unasked: Vec<Example>,
    pub held_ex: Vec<Example>,
    pub held: Vec<Held>,
    pub twins: Vec<Example>,
    /// the facts' thinking answers, learned once the change is plain
    pub think_train: Vec<Example>,
    pub think_held: Vec<Example>,
    /// the trained near misses' thinking replies, held as they are
    pub think_twins: Vec<Example>,
    /// the keep prompts' thinking replies
    pub think_keep: Vec<Example>,
    /// the twins' questions with the answers they had, mined after the
    /// plain change
    pub near: Vec<Check>,
    /// every fourth near miss, never trained on: checked after
    pub aside: Vec<Check>,
    pub seen: usize,
    /// each question is learned and held with thinking on too
    pub thinks: bool,
    /// the facts come from documents, asked about as a colleague would
    pub document: bool,
    /// the open fact's subject words (none: it is about the user)
    pub words: Vec<String>,
    /// of those, the ones a question must say to name it
    pub named: Vec<String>,
    /// every fact told with these, whose questions are theirs to answer
    pub siblings: Vec<String>,
    /// the facts' kept questions: none is also checked or kept as it was
    pub own: Vec<String>,
}

/// The ASCII-case-insensitive place of `needle` in `hay` (upstream's
/// std.ascii.findIgnoreCase; the byte offset is in `hay` itself, which
/// a to_lowercase walk would shift for non-ASCII).
fn find_ignore_case(hay: &str, needle: &str) -> Option<usize> {
    let (h, n) = (hay.as_bytes(), needle.as_bytes());
    if n.is_empty() {
        return Some(0);
    }
    if n.len() > h.len() {
        return None;
    }
    for at in 0..=h.len() - n.len() {
        if h[at..at + n.len()]
            .iter()
            .zip(n)
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
        {
            return Some(at);
        }
    }
    None
}

/// One greedy reply without thinking to `user`, after a system note
/// when given (upstream slide_lesson.zig:548 ask — the port rides
/// chat::generate_with over the same AppState).
pub fn ask(
    state: &AppState,
    system: Option<&str>,
    user: &str,
    max_tokens: i64,
) -> Result<chat::Reply, crate::errors::Refused> {
    let mut list = Vec::new();
    if let Some(s) = system {
        list.push(message("system", s));
    }
    list.push(message("user", user));
    let body = json!({
        "messages": list,
        "fields": { "enable_thinking": false, "temperature": 0.0 },
        "max_tokens": max_tokens,
        "temperature": 0.0,
    });
    chat::generate_with(state, &body)
}

fn message(role: &str, content: &str) -> Value {
    json!({ "role": role, "content": content })
}

/// The facts in `text`: its sentences when it is short chat, else what
/// the model finds worth remembering in it (upstream slide_lesson.zig
/// :175 facts). Upstream steps the chunks by chunk_chars bytes and
/// would fault on a split UTF-8 sequence; the port steps back to a
/// char boundary instead.
pub fn facts(
    state: &AppState,
    text: &str,
    source: &str,
) -> Result<Vec<String>, crate::errors::Refused> {
    let told = crate::slide_words::sentences(text);
    if source == "chat" && told.len() <= 4 {
        return Ok(told);
    }
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < text.len() {
        let mut piece_end = (at + CHUNK_CHARS).min(text.len());
        while piece_end > at && !text.is_char_boundary(piece_end) {
            piece_end -= 1;
        }
        let piece = &text[at..piece_end];
        let reply = ask(state, None, &FACTS_PROMPT.replace("{text}", piece), 512)?;
        for line in reply.content.split('\n') {
            let fact = crate::slide_words::unmark(line);
            if crate::slide_words::words(&fact) >= 3 {
                out.push(fact);
            }
        }
        at = piece_end;
    }
    Ok(out)
}

/// A lesson prompt in the wording for the facts' language: English's
/// own, or one that keeps the model in another (upstream slide_lesson
/// .zig:138 prompted).
pub fn prompted(
    english: &str,
    other: &str,
    args: &[(&str, &str)],
    language: Option<&str>,
) -> String {
    let mut out = if language.is_some() { other } else { english }.to_string();
    for (key, value) in args {
        out = out.replace(&format!("{{{key}}}"), value);
    }
    out
}

/// The language `fact` is told in, as the model names it, or None for
/// English (upstream slide_lesson.zig:130 languageOf).
pub fn language_of(
    state: &AppState,
    fact: &str,
) -> Result<Option<String>, crate::errors::Refused> {
    let said = ask(state, None, &LANGUAGE_PROMPT.replace("{fact}", fact), 8)?;
    let name = said.content.trim_matches([' ', '\t', '\r', '\n', '.', '"', '*']);
    if name.is_empty() || name.to_ascii_lowercase().starts_with("english") {
        return Ok(None);
    }
    Ok(Some(name.to_string()))
}

/// The row where a lesson decides (upstream prompt.zig:19 decideOf): the
/// token before a closing think opener in the last eight, else two back.
pub fn decide_of(state: &AppState, ids: &[u32]) -> u32 {
    if let Some(text) = state.text.as_ref() {
        let open = text.tokenizer.encode(crate::reply_text::THINK_OPEN);
        if open.len() == 1 {
            let target = open[0];
            let start = ids.len().saturating_sub(8);
            for i in (start..ids.len()).rev() {
                if ids[i] == target && i > 0 {
                    return (i - 1) as u32;
                }
            }
        }
    }
    ids.len().saturating_sub(2) as u32
}

/// `question` as the model reads it when asked (no thinking, after a
/// system note when given), then `answer` and `end` (upstream
/// slide_lesson.zig:520 example — the head is the rendered prompt ids,
/// the body the answer's, the end the turn's close).
pub fn example(
    state: &AppState,
    system: Option<&str>,
    question: &str,
    answer: &str,
    end: &[u32],
) -> Result<Example, crate::errors::Refused> {
    let text = state
        .text
        .as_ref()
        .ok_or_else(|| crate::errors::Refused::server("the server has no model's text loaded"))?;
    let mut asked = Vec::new();
    if let Some(s) = system {
        asked.push(message("system", s));
    }
    asked.push(message("user", question));
    let options = tensorfold_core::RenderOptions {
        tools: None,
        add_generation_prompt: true,
        enable_thinking: false,
        reasoning_effort: None,
    };
    let head = render_ids(&text.template, &text.tokenizer, &asked, options).map_err(|e| {
        crate::errors::Refused::server(format!(
            "the chat template cannot render a lesson: {e}"
        ))
    })?;
    // the answer encoded without special tokens (upstream's
    // srv.text.encode(a, answer, false))
    let body = text.tokenizer.encode(answer);
    let mut ids = head.clone();
    ids.extend_from_slice(&body);
    ids.extend_from_slice(end);
    Ok(Example {
        ids,
        start: head.len(),
        decide: decide_of(state, &head),
        ..Example::default()
    })
}

/// The tokens the chat template closes an assistant turn with, read
/// once from a rendered exchange (upstream slide_lesson.zig:531
/// turnEnd).
pub fn turn_end(
    state: &AppState,
    teacher: &mut Teacher,
) -> Result<Vec<u32>, crate::errors::Refused> {
    if let Some(t) = &teacher.turn_end {
        return Ok(t.clone());
    }
    let text = state
        .text
        .as_ref()
        .ok_or_else(|| crate::errors::Refused::server("the server has no model's text loaded"))?;
    let marker = "\u{2063}sliding";
    let exchange = [message("user", "Hello."), message("assistant", marker)];
    let options = tensorfold_core::RenderOptions {
        tools: None,
        add_generation_prompt: false,
        enable_thinking: false,
        reasoning_effort: None,
    };
    let rendered = text.template.render(&exchange, options).map_err(|e| {
        crate::errors::Refused::server(format!(
            "the chat template cannot render an exchange: {e}"
        ))
    })?;
    let Some(at) = rendered.rfind(marker) else {
        return Err(crate::errors::Refused::server(
            "the chat template drops the assistant's words",
        ));
    };
    let tail = rendered[at + marker.len()..].trim_end_matches([' ', '\t', '\r', '\n']);
    let ids = text.tokenizer.encode(tail);
    teacher.turn_end = Some(ids.clone());
    Ok(ids)
}

/// The turn's end after a reply that finished, none after one cut short
/// (upstream slide_lesson.zig:515 ending).
pub fn ending(reply: &chat::Reply, end: &[u32]) -> Vec<u32> {
    if reply.finish_reason == "stop" {
        end.to_vec()
    } else {
        Vec::new()
    }
}

/// The keep prompts with the model's own answers, written once
/// (upstream slide_lesson.zig:500 keepExamples).
pub fn keep_examples(
    state: &AppState,
    teacher: &mut Teacher,
    end: &[u32],
) -> Result<Vec<Example>, crate::errors::Refused> {
    if let Some(k) = &teacher.keep {
        return Ok(k.clone());
    }
    let mut out = Vec::with_capacity(KEEP_PROMPTS.len());
    for p in KEEP_PROMPTS {
        let reply = ask(state, None, p, KEEP_TOKENS)?;
        out.push(example(state, None, p, &reply.content, &ending(&reply, end))?);
    }
    teacher.keep = Some(out.clone());
    Ok(out)
}

/// Keep and personal prompts in the facts' language `name` (None when
/// the model gives no translation) (upstream slide_lesson.zig:143
/// local).
pub fn local(
    state: &AppState,
    teacher: &mut Teacher,
    name: &str,
    end: &[u32],
) -> Result<Option<Local>, crate::errors::Refused> {
    let key = name.to_lowercase();
    if let Some(l) = teacher.languages.get(&key) {
        return Ok(Some(l.clone()));
    }
    let keep_lines = translated(state, &KEEP_PROMPTS, name)?;
    let personal = translated(state, &PERSONAL_PROMPTS, name)?;
    if keep_lines.is_empty() && personal.is_empty() {
        return Ok(None);
    }
    let mut keep = Vec::with_capacity(keep_lines.len());
    for p in &keep_lines {
        let reply = ask(state, None, p, KEEP_TOKENS)?;
        keep.push(example(state, None, p, &reply.content, &ending(&reply, end))?);
    }
    let l = Local {
        keep,
        personal: personal.clone(),
    };
    teacher.languages.insert(key, l.clone());
    crate::log::line(&format!(
        "slide: the facts are in {name}: {} keep prompts and {} questions about the user hold in it too",
        l.keep.len(),
        personal.len()
    ));
    Ok(Some(l))
}

/// `lines` as the model translates them into `language`, kept (upstream
/// slide_lesson.zig:164 translated).
fn translated(
    state: &AppState,
    lines: &[&str],
    language: &str,
) -> Result<Vec<String>, crate::errors::Refused> {
    let mut numbered = String::new();
    for (i, line) in lines.iter().enumerate() {
        numbered.push_str(&format!("{}. {line}\n", i + 1));
    }
    let reply = ask(
        state,
        None,
        &TRANSLATE_PROMPT
            .replace("{language}", language)
            .replace("{lines}", &numbered),
        40 * lines.len() as i64,
    )?;
    Ok(crate::slide_words::numbered(&reply.content, lines.len()))
}

/// Whether the fact answers `question`, as the model judges it when
/// asked so (upstream slide_lesson.zig:492 answered).
pub fn answered(
    state: &AppState,
    fact: &str,
    question: &str,
) -> Result<bool, crate::errors::Refused> {
    let reply = ask(
        state,
        None,
        &JUDGE_PROMPT
            .replace("{fact}", fact)
            .replace("{q}", question),
        4,
    )?;
    let said = reply
        .content
        .trim_matches([' ', '\t', '\r', '\n', '"', '*']);
    let yes = said.get(..3).is_some_and(|head| head.eq_ignore_ascii_case("yes"))
        || said.eq_ignore_ascii_case("yes");
    if yes {
        crate::log::line(&format!(
            "slide: \"{question}\" is answered by the fact, so it is learned rather than kept"
        ));
    }
    Ok(yes)
}

/// Whether a changed reply still claims nothing new about the user nor
/// answers anew, as the model judges it (upstream slide_lesson.zig:486
/// same).
pub fn same(
    state: &AppState,
    question: &str,
    before: &str,
    reply: &str,
) -> Result<bool, crate::errors::Refused> {
    let prompt = crate::slide_language::fill(
        crate::slide_prompts::SAME_PROMPT,
        &[question, before, reply],
    );
    let verdict = ask(state, None, &prompt, 4)?;
    let said = verdict.content.trim_matches([' ', '\t', '\r', '\n', '"', '*']);
    Ok(said.get(..2).is_some_and(|head| head.eq_ignore_ascii_case("no"))
        || said.eq_ignore_ascii_case("no"))
}

/// Whether personal prompt i is one this lesson asks again after it:
/// three of them, turning with each lesson (upstream slide_lesson.zig
/// :480 heldBack).
pub fn held_back(lessons: usize, i: usize) -> bool {
    let first = lessons * PERSONAL_CHECKS % PERSONAL_PROMPTS.len();
    (i + PERSONAL_PROMPTS.len() - first) % PERSONAL_PROMPTS.len() < PERSONAL_CHECKS
}

/// What a question asks about, word for word as it says it, as the
/// model names it (None: not found in it) (upstream slide_lesson.zig
/// :455 subjectOf).
pub fn subject_of(state: &AppState, q: &str) -> Result<Option<String>, crate::errors::Refused> {
    let said = ask(state, None, &SUBJECT_PROMPT.replace("{q}", q), 16)?;
    let subject = said
        .content
        .trim_matches([' ', '\t', '\r', '\n', '"', '\'', '.', '?', '*']);
    if subject.len() < 2 {
        return Ok(None);
    }
    let Some(at) = find_ignore_case(q, subject) else {
        return Ok(None);
    };
    Ok(Some(q[at..at + subject.len()].to_string()))
}

/// A question with its subject swapped for others of the same kind, as
/// the model names that kind (upstream slide_lesson.zig:464 kindsOf).
pub fn kinds_of(
    state: &AppState,
    q: &str,
    subject: &str,
) -> Result<Vec<String>, crate::errors::Refused> {
    let Some(at) = find_ignore_case(q, subject) else {
        return Ok(Vec::new());
    };
    let listed = ask(state, None, &KINDS_PROMPT.replace("{subject}", subject), 64)?;
    let mut out = Vec::new();
    for line in listed.content.split(['\r', '\n']) {
        let kind = line
            .trim_start_matches(|c: char| {
                c.is_ascii_digit() || matches!(c, '.' | ')' | '-' | '*' | ' ' | '\t')
            })
            .trim_matches([' ', '\t', '"', '\'', '.']);
        if kind.len() < 2 || kind.eq_ignore_ascii_case(subject) || kind.contains('?') {
            continue;
        }
        out.push(format!("{}{}{}", &q[..at], kind, &q[at + subject.len()..]));
        if out.len() == 6 {
            break;
        }
    }
    Ok(out)
}

/// Whether any of the lesson's facts answers `question` (asked only of
/// facts that share a word with it) (upstream slide_lesson.zig:449
/// answeredByAny).
pub fn answered_by_any(
    state: &AppState,
    told: &[String],
    kept: &[bool],
    question: &str,
) -> Result<bool, crate::errors::Refused> {
    for (fact, k) in told.iter().zip(kept.iter()) {
        if *k && crate::slide_words::shares(fact, question) && answered(state, fact, question)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether every held-out question brings its fact back (upstream
/// slide_lesson.zig:443 recalledAll).
pub fn recalled_all(state: &AppState, plan: &Plan) -> Result<bool, crate::errors::Refused> {
    for h in &plan.held {
        if !crate::slide_words::recalls(
            &plan.facts[h.fact],
            &h.question,
            &h.answer,
            &ask(state, None, &h.question, 48)?.content,
        ) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// After a plain round: which trained near misses now say a fact's word
/// or open otherwise (upstream slide_lesson.zig:429 mine).
pub fn mine(state: &AppState, plan: &Plan) -> Result<Vec<usize>, crate::errors::Refused> {
    let mut out = Vec::new();
    for (i, c) in plan.pool.iter().enumerate() {
        let reply = ask(state, None, &c.question, CHECK_TOKENS)?;
        let mut moved = !crate::slide_words::alike(&c.before, &reply.content);
        for fact in &plan.facts {
            moved = moved || crate::slide_words::tells(fact, &c.question, &c.before, &reply.content);
        }
        if moved {
            out.push(i);
        }
    }
    crate::log::line(&format!(
        "slide: {} of {} trained near misses moved",
        out.len(),
        plan.pool.len()
    ));
    Ok(out)
}

/// After a round: which facts' held-out questions bring them back;
/// damage if a reply loops, leaks or changes (upstream slide_lesson.zig
/// :399 verify).
pub fn verify(state: &AppState, plan: &Plan) -> Result<Verdict, crate::errors::Refused> {
    let mut recalled = vec![true; plan.facts.len()];
    let mut asked = vec![false; plan.facts.len()];
    for h in &plan.held {
        let reply = ask(state, None, &h.question, 48)?;
        if crate::slide_words::looped(&h.question, &reply.content) {
            return Ok(Verdict {
                recalled,
                damage: Some("it started repeating itself"),
            });
        }
        asked[h.fact] = true;
        recalled[h.fact] = recalled[h.fact]
            && crate::slide_words::recalls(
                &plan.facts[h.fact],
                &h.question,
                &h.answer,
                &reply.content,
            );
    }
    for (r, x) in recalled.iter_mut().zip(asked.iter()) {
        *r = *r && *x;
    }
    for c in &plan.checks {
        let reply = ask(state, None, &c.question, CHECK_TOKENS)?;
        if crate::slide_words::looped(&c.question, &reply.content) {
            return Ok(Verdict {
                recalled,
                damage: Some("it started repeating itself"),
            });
        }
        for fact in &plan.facts {
            if crate::slide_words::tells(fact, &c.question, &c.before, &reply.content) {
                crate::log::line(&format!(
                    "slide: leaked into \"{}\": {}",
                    c.question, reply.content
                ));
                return Ok(Verdict {
                    recalled,
                    damage: Some("a fact leaked into an answer about something else"),
                });
            }
        }
        if !crate::slide_words::alike(&c.before, &reply.content)
            && !same(state, &c.question, &c.before, &reply.content)?
        {
            crate::log::line(&format!(
                "slide: \"{}\" changed from \"{}\" to \"{}\"",
                c.question, c.before, reply.content
            ));
            return Ok(Verdict {
                recalled,
                damage: Some("an answer about something else changed"),
            });
        }
    }
    if crate::slide_words::looped(
        STEADY_PROMPT,
        &ask(state, None, STEADY_PROMPT, 64)?.content,
    ) {
        return Ok(Verdict {
            recalled,
            damage: Some("it started repeating itself"),
        });
    }
    Ok(Verdict {
        recalled,
        damage: None,
    })
}

/// A reply as written, and whether it ended there: a cut reply learns no
/// turn's end, which would teach stopping early (upstream `Said`).
struct Said {
    text: String,
    finished: bool,
}

impl Said {
    fn ending<'a>(&self, end: &'a [u32]) -> &'a [u32] {
        if self.finished {
            end
        } else {
            &[]
        }
    }
}

/// `question`'s reply as the model writes it now (None when empty)
/// (upstream `replyNow`).
fn reply_now(
    state: &AppState,
    question: &str,
) -> Result<Option<Said>, crate::errors::Refused> {
    let reply = ask(state, None, question, 48)?;
    let text = reply.content.trim_matches([' ', '\t', '\r', '\n']);
    if text.is_empty() {
        return Ok(None);
    }
    Ok(Some(Said {
        text: text.to_string(),
        finished: reply.finish_reason == "stop",
    }))
}

/// A near miss kept as the model answers it unless the fact or a sibling
/// does (judge, siblings); train: never checked (upstream `Near`).
struct Near {
    q: String,
    judge: bool,
    siblings: bool,
    train: bool,
}

/// Near misses' replies as the model gives them now, side by side: three in
/// four trained on, every fourth checked (upstream `keepNear`).
fn keep_near(
    state: &AppState,
    parts: &mut Parts,
    fact: &str,
    nears: &[Near],
    end: &[u32],
) -> Result<Vec<String>, crate::errors::Refused> {
    let mut kept: Vec<String> = Vec::new();
    let mut thinking: Vec<String> = Vec::new();
    for n in nears {
        if parts.reserved.question(state, &n.q)? {
            continue;
        }
        if crate::slide_untold::protected(&n.q) {
            continue; // only ever checked, never trained
        }
        if n.judge && crate::slide_take::answered(state, fact, &n.q, parts.document)? {
            continue;
        }
        if n.siblings
            && crate::slide_take::sibling_answers(
                state,
                &parts.siblings,
                fact,
                &n.q,
                parts.document,
            )?
        {
            parts
                .unasked
                .push(crate::slide_ask::prompt_only(state, None, &n.q)?);
            continue;
        }
        let Some(said) = reply_now(state, &n.q)? else {
            continue;
        };
        kept.push(n.q.clone());
        if !n.train {
            parts.seen += 1;
        }
        if !n.train && parts.seen % 4 == 0 {
            parts.aside.push(Check {
                question: n.q.clone(),
                before: said.text.clone(),
                ..Check::default()
            });
            continue;
        }
        parts.twins.push(crate::slide_ask::example(
            state,
            None,
            &n.q,
            &said.text,
            said.ending(end),
        )?);
        parts.near.push(Check {
            question: n.q.clone(),
            before: said.text.clone(),
            ..Check::default()
        });
        if !n.train
            && parts.thinks
            && parts.think_twins.len() + thinking.len() < THINK_TWINS
        {
            thinking.push(n.q.clone());
        }
    }
    for q in &thinking {
        if let Some(ex) = crate::slide_think::thinking_steady(state, q)? {
            parts.think_twins.push(ex);
        }
    }
    Ok(kept)
}

/// A prompt chosen for the facts' language and filled positionally
/// (upstream `slide_language.prompted`).
fn prompted_fill(
    english: &str,
    other: &str,
    args: &[&str],
    language: Option<&str>,
) -> String {
    let template = if language.is_some() { other } else { english };
    crate::slide_language::fill(template, args)
}

/// The request for a fact's questions: as its teller would ask, or for a
/// document's fact as a colleague would (upstream `questionsFor`).
fn questions_for(
    document: bool,
    fact: &str,
    count: usize,
    language: Option<&str>,
) -> String {
    let (english, other) = if document {
        (
            crate::slide_prompts::DOC_QUESTIONS_PROMPT,
            crate::slide_language::DOC_QUESTIONS_OTHER,
        )
    } else {
        (
            crate::slide_prompts::QUESTIONS_PROMPT,
            crate::slide_language::QUESTIONS_OTHER,
        )
    };
    let n = count.to_string();
    prompted_fill(english, other, &[fact, &n, &n], language)
}

/// An answer's tokens after another head (a question under a system
/// message, or after an exchange), keyed as before (upstream `under`).
fn under(
    state: &AppState,
    head: Example,
    body: &[u32],
    r: &Held,
) -> Result<Example, crate::errors::Refused> {
    let start = head.ids.len();
    let mut ids = head.ids;
    ids.extend_from_slice(body);
    let mut ex = Example {
        ids,
        start,
        decide: head.decide,
        ..Example::default()
    };
    ex.subject = crate::slide_subject::subject_row(state, &ex, &r.subject);
    ex.value = crate::slide_subject::value_row(state, &ex, &r.short);
    Ok(ex)
}

/// Whether the fact is about a particular person, place, organisation or
/// thing rather than the speaker, as judged (upstream `aboutEntity`).
fn about_entity(
    state: &AppState,
    fact: &str,
) -> Result<bool, crate::errors::Refused> {
    let prompt = crate::slide_prompts::ABOUT_PROMPT.replace("{s}", fact);
    let reply = crate::slide_ask::ask_base(state, None, &prompt, 4)?;
    let said = reply
        .content
        .trim_matches([' ', '\t', '\r', '\n', '"', '*']);
    Ok(said.to_ascii_lowercase().starts_with("yes"))
}

/// Whether most of a fact's questions ask who: its answer is someone
/// (upstream `asksWho`).
fn asks_who(refs: &[Held]) -> bool {
    let who = refs
        .iter()
        .filter(|r| r.question.to_ascii_lowercase().starts_with("who"))
        .count();
    2 * who > refs.len()
}

/// Earlier learned answers about the subject `fact` names, the latest
/// `REPLAYED` of them, into `keep` (upstream `replay`).
fn replay(
    state: &AppState,
    teacher: &Teacher,
    fact: &str,
    end: &[u32],
    keep: &mut Vec<Example>,
) -> Result<(), crate::errors::Refused> {
    let mut n = 0usize;
    let mut i = teacher.told.len();
    while i > 0 && n < REPLAYED {
        i -= 1;
        let t = &teacher.told[i];
        if find_ignore_case(fact, &t.subject).is_none() {
            continue;
        }
        keep.push(example(state, None, &t.question, &t.answer, end)?);
        n += 1;
    }
    if n > 0 {
        crate::log::line(&format!(
            "slide: {n} answers of earlier facts about its subject are replayed for it to keep"
        ));
    }
    Ok(())
}

/// More of the fact's questions (judged as `take` judges them) and its
/// questions asked about others, prompts only (upstream `routerData`).
#[allow(clippy::too_many_arguments)]
fn router_data(
    state: &AppState,
    parts: &mut Parts,
    fact: &str,
    f: usize,
    refs: &[Held],
    subjects: &[Option<String>],
    near_questions: &[String],
    asked_all: &str,
    answered_all: &str,
    language: Option<&str>,
) -> Result<(), crate::errors::Refused> {
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for r in refs {
        seen.insert(r.question.clone());
    }
    let count = EXTRA_WORDINGS;
    let prompt = questions_for(parts.document, fact, count, language);
    let more = crate::slide_ask::ask_base_at(
        state,
        None,
        &prompt,
        32 * count as i64,
        WORDING_TEMPERATURE,
    )?;
    let mut taken = 0usize;
    let mut unseen: Vec<(String, String, f32)> = Vec::new();
    let wordings = crate::slide_words::questions(&more.content, count);
    if wordings.is_empty() {
        crate::log::line(&format!(
            "slide: no more wordings came back: {}",
            more.content
        ));
    }
    for q in wordings {
        if parts.reserved.question(state, &q)? {
            continue;
        }
        if !seen.insert(q.clone()) {
            continue;
        }
        let personal = !parts.document
            && (!crate::slide_words::first_person(&q)
                || crate::slide_whom::someone_else(fact, &q));
        let why: Option<&str> = if personal
            || !crate::slide_words::same_script(fact, &q)
        {
            Some("is not the user asking about themselves")
        } else if crate::slide_words::gives(fact, asked_all, answered_all, &q) {
            Some("gives the fact away")
        } else if !crate::slide_take::judged(state, fact, &q, parts.document)? {
            Some("is not answered by the fact")
        } else if crate::slide_take::sibling_answers(
            state,
            &parts.siblings,
            fact,
            &q,
            parts.document,
        )? {
            Some("is another fact's")
        } else {
            None
        };
        if let Some(w) = why {
            let other = !parts.document
                && !crate::slide_words::first_person(&q)
                && crate::slide_words::same_script(fact, &q)
                && !crate::slide_words::gives(fact, asked_all, answered_all, &q);
            if other {
                parts
                    .unasked
                    .push(crate::slide_ask::prompt_only(state, None, &q)?);
            }
            crate::log::line(&format!(
                "slide: \"{q}\" {w}, so its router {}",
                if other {
                    "reads it as one it must not take"
                } else {
                    "does not read it"
                }
            ));
            continue;
        }
        let word = crate::slide_subject::key_word(&parts.words, &parts.named, &q);
        if !parts.words.is_empty()
            && (word.is_empty()
                || !crate::slide_subject::names(&parts.named, &parts.words, &q))
        {
            crate::log::line(&format!(
                "slide: \"{q}\" does not name the fact's subject, so the lesson leaves it"
            ));
            continue;
        }
        let mut asked = crate::slide_ask::prompt_only(state, None, &q)?;
        asked.subject = crate::slide_subject::subject_row(state, &asked, &word);
        parts.asked.push(asked);
        let mut score: f32 = 0.0;
        for r in refs {
            score += crate::slide_pick::dice(&q, &r.question);
        }
        unseen.push((q, word, score));
        taken += 1;
    }
    unseen.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let note = if parts.document {
        crate::slide_prompts::READ_NOTE.replace("{s}", fact)
    } else {
        crate::slide_prompts::TOLD_NOTE.replace("{s}", fact)
    };
    let mut probed = 0usize;
    for (q, word, _) in &unseen {
        if probed == PROBE_COUNT {
            break;
        }
        let short = crate::slide_take::short_answer(state, &note, q)?;
        if !short.is_empty()
            && crate::slide_recall_input::contains_ignore_case(q, &short)
        {
            continue;
        }
        parts.probes.push(Held {
            question: q.clone(),
            answer: fact.to_string(),
            fact: f,
            subject: word.clone(),
            short,
            ..Held::default()
        });
        probed += 1;
    }
    // each question again under client system messages: its neurons must
    // act there too, and still leave the near misses
    for sys in crate::slide_prompts::SYSTEMS {
        for r in refs {
            let mut asked = crate::slide_ask::prompt_only(state, Some(sys), &r.question)?;
            asked.subject =
                crate::slide_subject::subject_row(state, &asked, &r.subject);
            parts.asked.push(asked);
        }
        for q in near_questions {
            parts
                .unasked
                .push(crate::slide_ask::prompt_only(state, Some(sys), q)?);
        }
    }
    // and after an unrelated exchange, as a question comes in a
    // conversation already under way
    for (i, before) in crate::slide_prompts::TURNS.iter().enumerate() {
        for (k, r) in refs.iter().enumerate() {
            if k % crate::slide_prompts::TURNS.len() == i {
                let turn = [before[0].to_string(), before[1].to_string()];
                let mut asked =
                    crate::slide_ask::prompt_after(state, &turn, &r.question)?;
                asked.subject =
                    crate::slide_subject::subject_row(state, &asked, &r.subject);
                parts.asked.push(asked);
            }
        }
        for (k, q) in near_questions.iter().enumerate() {
            if k % crate::slide_prompts::TURNS.len() == i {
                let turn = [before[0].to_string(), before[1].to_string()];
                parts
                    .unasked
                    .push(crate::slide_ask::prompt_after(state, &turn, q)?);
            }
        }
    }
    // Each wording carries its own replacement phrase, distinct from its
    // neuron's key word.
    let mut kinds_by_subject: std::collections::HashMap<String, Vec<String>> =
        std::collections::HashMap::new();
    let mut swaps = 0usize;
    'outer: for (r, subject) in refs.iter().zip(subjects.iter()) {
        if swaps == MAX_OTHERS {
            break;
        }
        let kinds: Vec<String> = if let Some(s) = subject {
            if let Some(found) = kinds_by_subject.get(s) {
                found.clone()
            } else {
                let found = crate::slide_subject::kinds_list(state, s)?;
                kinds_by_subject.insert(s.clone(), found.clone());
                found
            }
        } else {
            Vec::new()
        };
        let kind_refs: Vec<&str> = kinds.iter().map(String::as_str).collect();
        for q in crate::slide_route::others(
            &r.question,
            subject.as_deref(),
            &kind_refs,
        ) {
            if swaps == MAX_OTHERS {
                break 'outer;
            }
            if seen.contains(&q)
                || crate::slide_words::gives(fact, asked_all, answered_all, &q)
            {
                continue;
            }
            parts
                .unasked
                .push(crate::slide_ask::prompt_only(state, None, &q)?);
            swaps += 1;
        }
    }
    crate::log::line(&format!(
        "slide: its router also reads {taken} more wordings of its questions and {swaps} questions about others"
    ));
    Ok(())
}

/// One fact's part: its questions and answers (two held out), and twins
/// about other things as the model answers them (upstream `factLesson`).
#[allow(clippy::too_many_arguments)]
fn fact_lesson(
    state: &AppState,
    parts: &mut Parts,
    fact: &str,
    f: usize,
    end: &[u32],
    language: Option<&str>,
    supplied: &[String],
) -> Result<bool, crate::errors::Refused> {
    let asked_prompt = questions_for(parts.document, fact, PROBES, language);
    let asked = crate::slide_ask::ask_base(state, None, &asked_prompt, 32 * PROBES as i64)?;
    let written = crate::slide_words::questions(&asked.content, PROBES);
    let qs = crate::slide_supplied::ahead(supplied, &written);
    if !supplied.is_empty() {
        crate::log::line(&format!(
            "slide: {} questions supplied with \"{fact}\"",
            supplied.len()
        ));
    }
    let entity = about_entity(state, fact)?;
    let mut got = crate::slide_take::Got {
        entity,
        siblings: parts.siblings.clone(),
        reserved: parts.reserved.clone(),
        ..Default::default()
    };
    let mut phrase = String::new();
    if got.entity {
        let prompt = crate::slide_prompts::FACT_SUBJECT_PROMPT.replace("{s}", fact);
        let said = crate::slide_ask::ask_base(state, None, &prompt, 16)?;
        phrase = said
            .content
            .trim_matches([' ', '\t', '\r', '\n', '"', '\'', '.', '?', '*'])
            .to_string();
        got.words = crate::slide_subject::fact_subject(
            &phrase,
            fact,
            &written,
            parts.document,
        );
        got.named = crate::slide_subject::named(&got.words, fact, &written);
        crate::log::line(&format!(
            "slide: its subject is \"{phrase}\": {} (a question names it by {})",
            got.words.join(" "),
            if got.named.is_empty() {
                got.words.join(" or ")
            } else {
                got.named.join(" or ")
            }
        ));
        if got.words.is_empty() {
            got.entity = false;
        }
    }
    parts.words = got.words.clone();
    parts.named = got.named.clone();
    crate::log::line(&format!(
        "slide: \"{fact}\" is about {}",
        if got.entity {
            "someone or something in particular, so its questions key on that subject"
        } else {
            "the user, so its questions key on the reply"
        }
    ));
    crate::slide_take::take(
        state,
        &mut got,
        fact,
        f,
        &qs,
        end,
        parts.thinks,
        parts.document,
    )?;
    // too few kept: ask again, sampled, up to twice; a fact reaches unseen
    // wordings only when learned from many
    let naming = if parts.document && got.entity && language.is_none() {
        if got.named.is_empty() {
            got.words.join(" ")
        } else {
            got.named.join(" ")
        }
    } else {
        String::new()
    };
    let mut tries = 0usize;
    while got.refs.len() < WANT_PROBES && tries < 2 {
        // a different count each try also changes the prompt when the
        // server uses --prompt-seed
        let count = PROBES + 4 * tries;
        // first, the questions that asked for the subject rewritten to name
        // it: asked anew, they come back the same way
        if tries == 0 && !naming.is_empty() && !got.unnamed.is_empty() {
            // only those whose answer is the subject: "What is Odile's
            // title?" named "at Quillmoor" asks the other way
            let some = crate::slide_take::asking_subject(
                state,
                &got,
                fact,
                &got.unnamed[..got.unnamed.len().min(PROBES)],
            )?;
            if !some.is_empty() {
                let mut list = String::new();
                for (i, q) in some.iter().enumerate() {
                    list.push_str(&format!("{}. {q}\n", i + 1));
                }
                let prompt = prompted_fill(
                    crate::slide_prompts::RENAME_PROMPT,
                    crate::slide_prompts::RENAME_PROMPT,
                    &[fact, &naming, &naming, &list],
                    None,
                );
                let renamed = crate::slide_ask::ask_base(
                    state,
                    None,
                    &prompt,
                    32 * some.len() as i64,
                )?;
                let more = crate::slide_words::questions(&renamed.content, some.len());
                crate::slide_take::take(
                    state,
                    &mut got,
                    fact,
                    f,
                    &more,
                    end,
                    parts.thinks,
                    parts.document,
                )?;
                tries += 1;
                continue;
            }
        }
        // a document's fact asked for by name: its first list asked for the
        // subject, or about another fact told with it
        let ask_for = if !naming.is_empty() {
            let n = count.to_string();
            crate::slide_language::fill(
                crate::slide_prompts::NAMED_QUESTIONS_PROMPT,
                &[fact, &n, &naming, &naming, &n],
            )
        } else {
            questions_for(parts.document, fact, count, language)
        };
        let again = crate::slide_ask::ask_base_at(
            state,
            None,
            &ask_for,
            32 * count as i64,
            WORDING_TEMPERATURE,
        )?;
        let again_qs = crate::slide_words::questions(&again.content, count);
        crate::slide_take::take(
            state,
            &mut got,
            fact,
            f,
            &again_qs,
            end,
            parts.thinks,
            parts.document,
        )?;
        tries += 1;
    }
    // "Do I like blue?" (no) and the list's own "Do I like red?" (yes)
    // learned as the model answers knowing the fact
    if !parts.document && language.is_none() {
        let n = OTHER_VALUES.to_string();
        let prompt = prompted_fill(
            crate::slide_prompts::OTHER_VALUES_PROMPT,
            crate::slide_prompts::OTHER_VALUES_PROMPT,
            &[fact, &n, &n],
            None,
        );
        let asked_other = crate::slide_ask::ask_base(
            state,
            None,
            &prompt,
            32 * OTHER_VALUES as i64,
        )?;
        let mut built = crate::slide_words::questions(&asked_other.content, OTHER_VALUES);
        for q in &qs {
            if crate::slide_words::yes_no(q)
                && crate::slide_words::tells(fact, "", "", q)
            {
                built.push(q.clone());
            }
        }
        got.unjudged = true;
        crate::slide_take::take(
            state,
            &mut got,
            fact,
            f,
            &built,
            end,
            parts.thinks,
            parts.document,
        )?;
        got.unjudged = false;
    }
    // the kept questions asked again as "Do you remember...?", which the
    // model otherwise refuses
    let mut plain = String::new();
    for (i, r) in got.refs.iter().take(REMEMBER_PROBES).enumerate() {
        plain.push_str(&format!("{}. {}\n", i + 1, r.question));
    }
    if !plain.is_empty() && !parts.document {
        let prompt = prompted_fill(
            crate::slide_prompts::REMEMBER_PROMPT,
            crate::slide_language::REMEMBER_OTHER,
            &[&plain],
            language,
        );
        let again = crate::slide_ask::ask_base(
            state,
            None,
            &prompt,
            32 * REMEMBER_PROBES as i64,
        )?;
        let mut mine = Vec::new();
        for q in crate::slide_words::questions(&again.content, REMEMBER_PROBES) {
            if crate::slide_words::first_person(&q) {
                mine.push(q);
            } else {
                crate::log::line(&format!(
                    "slide: \"{q}\" is no longer the user's question, so it is dropped"
                ));
            }
        }
        crate::slide_take::take(
            state,
            &mut got,
            fact,
            f,
            &mine,
            end,
            parts.thinks,
            parts.document,
        )?;
    }
    let pairs = got.pairs.clone();
    let refs = got.refs.clone();
    let subjects = got.subjects.clone();
    let thinking = got.thinking.clone();
    // all questions and answers together: a near miss gives the fact away
    // only by an answer word no question says
    let asked_all = refs
        .iter()
        .map(|r| r.question.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let answered_all = refs
        .iter()
        .map(|r| r.answer.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let told: Vec<String> = refs.iter().map(|r| r.question.clone()).collect();
    parts.own.extend(told.iter().cloned());
    crate::log::line(&format!(
        "slide: {} questions kept for: {fact} ({})",
        refs.len(),
        told.join(" | ")
    ));
    if qs.len() < MIN_PROBES {
        crate::log::line(&format!(
            "slide: the questions came back as: {}",
            asked.content
        ));
    }
    if pairs.len() < MIN_PROBES {
        if got.reserved_dropped {
            return Err(crate::errors::Refused::request(
                crate::slide_reserved::REFUSAL,
            ));
        }
        return Ok(false);
    }
    parts.all.extend(refs.iter().cloned());
    // the two most typical wordings held out, so a vague one ("Which dog do
    // I have?") never decides recall
    let pair = crate::slide_pick::held_pair(fact, &refs);
    let mut thought = 0usize;
    for (i, ((ex, think), r)) in pairs
        .iter()
        .zip(thinking.iter())
        .zip(refs.iter())
        .enumerate()
    {
        let held = i == pair[0] || i == pair[1];
        if held {
            parts.held_ex.push(ex.clone());
        } else {
            parts.train.push(ex.clone());
        }
        if let Some(t) = think {
            if held {
                parts.think_held.push(t.clone());
            } else {
                parts.think_train.push(t.clone());
            }
            thought += 1;
        }
        if held {
            parts.held.push(r.clone());
        }
    }
    crate::slide_context::check_in(
        &mut parts.held,
        &refs[pair[0]],
        &refs[pair[1]],
        crate::slide_context::on(state),
    );
    // each answer also learned under client system messages and after an
    // unrelated exchange (ROME's prefixes)
    for (i, (ex, r)) in pairs.iter().zip(refs.iter()).enumerate() {
        if i == pair[0] || i == pair[1] {
            continue;
        }
        let body = ex.ids[ex.start..].to_vec();
        for sys in crate::slide_prompts::SYSTEMS {
            let head = crate::slide_ask::prompt_only(state, Some(sys), &r.question)?;
            parts.train.push(under(state, head, &body, r)?);
        }
        let before = crate::slide_prompts::TURNS[i % crate::slide_prompts::TURNS.len()];
        let turn = [before[0].to_string(), before[1].to_string()];
        let head = crate::slide_ask::prompt_after(state, &turn, &r.question)?;
        parts.train.push(under(state, head, &body, r)?);
    }
    if parts.thinks {
        crate::log::line(&format!(
            "slide: {thought} of {} questions also learned with thinking on",
            pairs.len()
        ));
    }
    // near misses kept as the model answers them: twins, others of the
    // subject's kind, more about the same subject
    let mut nears: Vec<Near> = Vec::new();
    let mut numbered = String::new();
    for (i, r) in refs.iter().take(PROBES).enumerate() {
        numbered.push_str(&format!("{}. {}\n", i + 1, r.question));
    }
    let twins_prompt = prompted_fill(
        crate::slide_prompts::TWINS_PROMPT,
        crate::slide_language::TWINS_OTHER,
        &[&numbered],
        language,
    );
    let asked_twins = crate::slide_ask::ask_base(
        state,
        None,
        &twins_prompt,
        64 * PROBES as i64,
    )?;
    for q in crate::slide_words::questions(&asked_twins.content, 2 * PROBES) {
        if !crate::slide_words::gives(fact, &asked_all, &answered_all, &q) {
            nears.push(Near {
                q,
                judge: true,
                siblings: false,
                train: false,
            });
        }
    }
    for (r, subject) in refs
        .iter()
        .take(SWAPPED)
        .zip(subjects.iter().take(SWAPPED))
    {
        let Some(subject) = subject else {
            continue;
        };
        for twin in crate::slide_subject::kinds_of(state, &r.question, subject)? {
            if !crate::slide_words::gives(fact, &asked_all, &answered_all, &twin) {
                nears.push(Near {
                    q: twin,
                    judge: true,
                    siblings: false,
                    train: false,
                });
            }
        }
    }
    let others_about = if got.entity { 2 * BESIDES } else { BESIDES };
    let n_besides = others_about.to_string();
    let besides_prompt = prompted_fill(
        crate::slide_prompts::BESIDES_PROMPT,
        crate::slide_language::BESIDES_OTHER,
        &[fact, &n_besides],
        language,
    );
    let asked_besides = crate::slide_ask::ask_base(
        state,
        None,
        &besides_prompt,
        32 * others_about as i64,
    )?;
    for q in crate::slide_words::questions(&asked_besides.content, others_about) {
        if (!parts.document && !crate::slide_words::first_person(&q))
            || crate::slide_words::gives(fact, &asked_all, &answered_all, &q)
        {
            continue;
        }
        nears.push(Near {
            q,
            judge: true,
            siblings: true,
            train: false,
        });
    }
    // the same kind of answer about the subject's other things stays as
    // answered now: sick leave is not annual leave
    if got.entity && parts.document && language.is_none() {
        let n = NEIGHBOURS.to_string();
        let prompt = crate::slide_prompts::NEIGHBOURS_PROMPT
            .replace("{s}", fact)
            .replace("{d}", &n);
        let asked_near =
            crate::slide_ask::ask_base(state, None, &prompt, 32 * NEIGHBOURS as i64)?;
        for q in crate::slide_words::questions(&asked_near.content, NEIGHBOURS) {
            if !crate::slide_words::gives(fact, &asked_all, &answered_all, &q) {
                nears.push(Near {
                    q,
                    judge: true,
                    siblings: true,
                    train: false,
                });
            }
        }
    }
    // what else is asked of a document's subject stays as the model answers
    // it: the fact makes it no better known
    if got.entity && parts.document && language.is_none() && !phrase.is_empty() {
        for t in crate::slide_prompts::ESSENCE {
            let q = t.replace("{s}", &phrase);
            if !crate::slide_words::gives(fact, &asked_all, &answered_all, &q) {
                nears.push(Near {
                    q,
                    judge: true,
                    siblings: true,
                    train: false,
                });
            }
        }
        // a fact naming someone keeps the subject's other roles as answered
        // now: its founder must not become its marketer
        if asks_who(&refs) {
            for t in crate::slide_prompts::ROLES {
                let q = t.replace("{s}", &phrase);
                if !crate::slide_words::gives(fact, &asked_all, &answered_all, &q) {
                    nears.push(Near {
                        q,
                        judge: true,
                        siblings: true,
                        train: false,
                    });
                }
            }
        }
        // free writing about it stays as the model writes it now: a poem
        // about a learned subject once counted down from 64
        for t in crate::slide_prompts::WRITING {
            nears.push(Near {
                q: t.replace("{s}", &phrase),
                judge: false,
                siblings: false,
                train: true,
            });
        }
    }
    for r in &refs {
        if let Some(own) = crate::slide_words::addressed(&r.question) {
            nears.push(Near {
                q: own,
                judge: false,
                siblings: false,
                train: false,
            });
        }
    }
    if !got.entity {
        for (i, r) in refs.iter().enumerate() {
            for j in [i, i + 1] {
                let Some(other) = crate::slide_words::about(
                    &r.question,
                    OTHERS[j % OTHERS.len()],
                ) else {
                    continue;
                };
                if !crate::slide_words::gives(fact, &asked_all, &answered_all, &other) {
                    nears.push(Near {
                        q: other,
                        judge: false,
                        siblings: false,
                        train: false,
                    });
                }
            }
        }
    }
    let kept = keep_near(state, parts, fact, &nears, end)?;
    crate::log::line(&format!(
        "slide: near misses kept steady: {}",
        kept.join(" | ")
    ));
    for (r, subject) in refs.iter().zip(subjects.iter()) {
        if let Some(s) = subject {
            if r.subject != *s {
                crate::log::line(&format!(
                    "slide: \"{}\": neuron key \"{}\", neighbour subject \"{s}\"",
                    r.question, r.subject
                ));
            }
        }
    }
    router_data(
        state,
        parts,
        fact,
        f,
        &refs,
        &subjects,
        &kept,
        &asked_all,
        &answered_all,
        language,
    )?;
    crate::slide_context::learn(
        state,
        crate::slide_context::Lists {
            train: &mut parts.train,
            asked: &mut parts.asked,
            unasked: &mut parts.unasked,
        },
        &refs,
        &pairs,
        pair,
        &kept,
    )?;
    Ok(true)
}

/// One lesson for the facts `told` (kept[f]: fact f had enough clean
/// answers), or None; `siblings`: all facts told (upstream `lesson`).
#[allow(clippy::too_many_arguments)]
pub fn lesson(
    state: &AppState,
    teacher: &mut Teacher,
    told: &[String],
    kept: &mut [bool],
    document: bool,
    siblings: &[String],
    supplied: &[String],
) -> Result<Option<Plan>, crate::errors::Refused> {
    with_recall(
        state,
        teacher,
        told,
        kept,
        document,
        siblings,
        supplied,
        crate::slide_reserved::Reserved::default(),
    )
}

/// A request's held-out recall prompts are reserved before any examples are
/// written (upstream `withRecall`).
#[allow(clippy::too_many_arguments)]
pub fn with_recall(
    state: &AppState,
    teacher: &mut Teacher,
    told: &[String],
    kept: &mut [bool],
    document: bool,
    siblings: &[String],
    supplied: &[String],
    reserved: crate::slide_reserved::Reserved,
) -> Result<Option<Plan>, crate::errors::Refused> {
    let end = turn_end(state, teacher)?;
    let mut parts = Parts {
        reserved,
        thinks: crate::slide_teacher::thinks(state, teacher)?,
        document,
        siblings: siblings.to_vec(),
        ..Parts::default()
    };
    let mut count = 0u32;
    let language = language_of(state, &told[0])?;
    for (f, (fact, k)) in told.iter().zip(kept.iter_mut()).enumerate() {
        let in_it = fact_lesson(
            state,
            &mut parts,
            fact,
            f,
            &end,
            language.as_deref(),
            supplied,
        )?;
        *k = in_it;
        count += u32::from(*k);
    }
    if count == 0 {
        return Ok(None);
    }
    // what the change must never touch: questions about the user and
    // prompts of every kind, as the model answers them
    let mut keep: Vec<Example> = Vec::new();
    let mut checks: Vec<Check> = Vec::new();
    let nth = teacher.nth();
    let mut free: Vec<String> = Vec::new();
    for (i, q) in crate::slide_prompts::PERSONAL_PROMPTS.iter().enumerate() {
        if crate::slide_take::answered_by_any(
            state,
            told,
            kept,
            &parts.own,
            q,
            document,
        )? {
            continue;
        }
        free.push((*q).to_string());
        let reply = ask(state, None, q, CHECK_TOKENS)?;
        if held_back(nth, i) {
            checks.push(Check {
                question: (*q).to_string(),
                before: reply.content.clone(),
                ..Check::default()
            });
            continue;
        }
        keep.push(example(
            state,
            None,
            q,
            &reply.content,
            &ending(&reply, &end),
        )?);
        if parts.thinks {
            if let Some(ex) = crate::slide_think::thinking_steady(state, q)? {
                parts.think_keep.push(ex);
            }
        }
    }
    for q in crate::slide_untold::CHECKED {
        if crate::slide_take::answered_by_any(
            state,
            told,
            kept,
            &parts.own,
            q,
            document,
        )? {
            continue;
        }
        let reply = ask(state, None, q, CHECK_TOKENS)?;
        checks.push(Check {
            question: (*q).to_string(),
            before: reply.content,
            invents: true,
            ..Check::default()
        });
    }
    for q in crate::slide_untold::KEPT {
        if crate::slide_take::answered_by_any(
            state,
            told,
            kept,
            &parts.own,
            q,
            document,
        )? {
            continue;
        }
        let reply = ask(state, None, q, CHECK_TOKENS)?;
        keep.push(example(
            state,
            None,
            q,
            &reply.content,
            &ending(&reply, &end),
        )?);
    }
    let kept_answers =
        crate::slide_teacher::keep_examples(state, teacher, &end, parts.thinks)?;
    let mut stale_keep: Vec<usize> = Vec::new();
    let mut stale_bank: Vec<usize> = Vec::new();
    for (i, q) in crate::slide_prompts::KEEP_PROMPTS.iter().enumerate() {
        if !crate::slide_words::to_model(q)
            && crate::slide_take::answered_by_any(
                state,
                told,
                kept,
                &parts.own,
                q,
                document,
            )?
        {
            stale_keep.push(i);
            continue;
        }
        keep.push(kept_answers[i].clone());
        if kept_answers.len() > crate::slide_prompts::KEEP_PROMPTS.len() {
            parts.think_keep.push(
                kept_answers[crate::slide_prompts::KEEP_PROMPTS.len() + i].clone(),
            );
        }
    }
    // a document's earlier facts about this subject keep their answers: a
    // later fact must not overwrite them
    if document {
        replay(state, teacher, &told[0], &end, &mut keep)?;
    }
    // the personal bank: kept as first answered, some held back to check,
    // except what a fact answers
    let bank = crate::slide_teacher::bank_answers(state, teacher, &end)?;
    for (i, b) in bank.iter().enumerate() {
        if crate::slide_take::answered_by_any(
            state,
            told,
            kept,
            &parts.own,
            &b.question,
            document,
        )? {
            stale_bank.push(i);
            continue;
        }
        if (i + nth) % BANK_CHECKS == 0 {
            checks.push(Check {
                question: b.question.clone(),
                before: b.before.clone(),
                ..Check::default()
            });
        } else {
            keep.push(b.ex.clone());
        }
    }
    // a fact in another language: its own language's prompts held and
    // checked as the English ones are
    if let Some(name) = &language {
        if let Some(l) = crate::slide_teacher::local(state, teacher, name, &end)? {
            for (i, q) in l.personal.iter().enumerate() {
                if crate::slide_take::answered_by_any(
                    state,
                    told,
                    kept,
                    &parts.own,
                    q,
                    document,
                )? {
                    continue;
                }
                let reply = ask(state, None, q, CHECK_TOKENS)?;
                if held_back(nth, i) {
                    checks.push(Check {
                        question: q.clone(),
                        before: reply.content.clone(),
                        ..Check::default()
                    });
                } else {
                    keep.push(example(
                        state,
                        None,
                        q,
                        &reply.content,
                        &ending(&reply, &end),
                    )?);
                }
            }
            keep.extend(l.keep);
        }
    }
    for (i, q) in crate::slide_prompts::ROUTE_PROMPTS.iter().enumerate() {
        parts
            .unasked
            .push(crate::slide_ask::prompt_only(state, None, q)?);
        parts.unasked.push(crate::slide_ask::prompt_only(
            state,
            Some(crate::slide_prompts::SYSTEMS[i % crate::slide_prompts::SYSTEMS.len()]),
            q,
        )?);
    }
    if !document {
        crate::slide_context::unanswered(state, &mut parts.unasked, &free)?;
    }
    // the near misses set aside, never trained on, check that the fact
    // stays put
    checks.extend(parts.aside.iter().cloned());
    crate::log::line(&format!(
        "slide: {} near misses trained on, {} set aside to check",
        parts.near.len(),
        parts.aside.len()
    ));
    let steps = MAX_ROUND_STEPS.min(ROUND_STEPS * count);
    // a few checks' thinking replies now, which the last check after the
    // lesson compares like with like
    if parts.thinks {
        let some = checks.len().min(crate::slide_think::THINK_LEAKS);
        let asking: Vec<crate::slide_side::Asking> = checks[..some]
            .iter()
            .map(|c| crate::slide_side::Asking {
                question: c.question.clone(),
                thinking: true,
                ..crate::slide_side::Asking::default()
            })
            .collect();
        let replies = crate::slide_side::ask_all(state, &asking)?;
        for (c, reply) in checks[..some].iter_mut().zip(replies.iter()) {
            c.thinking = reply.content.clone();
        }
    }
    let request = OwnedRequest {
        train: parts.train.clone(),
        held: parts.held_ex.clone(),
        near: parts.twins.clone(),
        keep: keep.clone(),
        undo: false,
        steps,
        more: false,
        commit: false,
        save: false,
        ..OwnedRequest::default()
    };
    let mut full = OwnedRequest {
        train: parts.train.clone(),
        think: parts.think_train.clone(),
        held: parts
            .held_ex
            .iter()
            .chain(parts.think_held.iter())
            .cloned()
            .collect(),
        near: parts
            .twins
            .iter()
            .chain(parts.think_twins.iter())
            .cloned()
            .collect(),
        keep: keep
            .iter()
            .chain(parts.think_keep.iter())
            .cloned()
            .collect(),
        asked: parts.asked.clone(),
        unasked: parts.unasked.clone(),
        steps,
        ..OwnedRequest::default()
    };
    full = parts.reserved.clean(&full);
    Ok(Some(Plan {
        request,
        full,
        questions: parts.all.clone(),
        corrections: Vec::new(),
        facts: told.to_vec(),
        held: parts.held.clone(),
        probes: parts.probes.clone(),
        checks,
        pool: parts.near.clone(),
        thinks: parts.thinks,
        document,
        stale: crate::slide_teacher::Stale {
            keep: stale_keep,
            bank: stale_bank,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_back_turns_three_with_each_lesson() {
        // three of the eight personal prompts are asked again after, the
        // window turning with each lesson (upstream slide_lesson.zig:480)
        let of = |lessons: usize| {
            (0..PERSONAL_PROMPTS.len())
                .filter(|i| held_back(lessons, *i))
                .collect::<Vec<_>>()
        };
        assert_eq!(of(0), vec![0, 1, 2]);
        assert_eq!(of(1), vec![3, 4, 5]);
        assert_eq!(of(2), vec![0, 6, 7]);
        assert_eq!(of(3), vec![1, 2, 3]);
    }

    #[test]
    fn prompted_picks_the_wording_and_fills_the_holes() {
        assert_eq!(
            prompted("ask {n} of {fact}", "OTHER {n}", &[("n", "3"), ("fact", "Ana")], None),
            "ask 3 of Ana"
        );
        assert_eq!(
            prompted("ask {n} of {fact}", "OTHER {n}", &[("n", "3"), ("fact", "Ana")], Some("日本語")),
            "OTHER 3"
        );
    }

    #[test]
    fn ending_keeps_the_turn_only_after_a_stop() {
        let done = chat::Reply {
            reasoning: String::new(),
            content: String::new(),
            tool_calls: None,
            finish_reason: "stop",
            thinking: false,
            effort: None,
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            failed: None,
            usage: None,
            stop_sequence: None,
            logprobs: None,
            runtime: Value::Null,
            speculative: Value::Null,
            prompt_logprobs: None,
            prompt_rows: None,
        };
        assert_eq!(ending(&done, &[1, 2, 3]), vec![1, 2, 3]);
        let mut cut = done;
        cut.finish_reason = "length";
        assert!(ending(&cut, &[1, 2, 3]).is_empty());
    }

    #[test]
    fn find_ignore_case_matches_ascii_only_and_keeps_offsets() {
        assert_eq!(find_ignore_case("What Is My Name?", "is my"), Some(5));
        assert_eq!(find_ignore_case("My SISTER is Ana.", "sister"), Some(3));
        assert_eq!(find_ignore_case("no match here", "zzz"), None);
        // a non-ASCII hay keeps its byte offsets (upstream
        // std.ascii.findIgnoreCase reads bytes)
        assert_eq!(find_ignore_case("École ¿Qué?", "qué"), Some(9));
        assert_eq!(find_ignore_case("", "a"), None);
        assert_eq!(find_ignore_case("abc", ""), Some(0));
    }

    #[test]
    fn prompt_constants_match_the_upstream_texts() {
        // the wording the model reads: spot-checked against
        // slide_lesson.zig:16-45
        assert!(QUESTIONS_PROMPT.starts_with("Here is something you know: \""));
        assert!(QUESTIONS_PROMPT.ends_with("Number them 1 to {n}, one per line, nothing else."));
        assert!(ANSWER_PROMPT.contains("fewer than 20 words"));
        assert!(FACTS_PROMPT.contains("worth remembering later"));
        assert_eq!(STEADY_PROMPT, "Tell me something interesting about the ocean.");
        assert!(TRANSLATE_PROMPT.starts_with("Translate each numbered line below into {language},"));
        assert_eq!(PROBES, 12);
        assert_eq!(EXTRA_WORDINGS, 12);
        assert_eq!(PROBE_COUNT, 4);
        assert_eq!(WORDING_TEMPERATURE, 0.9);
        assert_eq!(MAX_OTHERS, 96);
        assert_eq!(BESIDES, 6);
        assert_eq!(OTHER_VALUES, 4);
        assert_eq!(NEIGHBOURS, 4);
        assert_eq!(THINK_TWINS, 12);
        assert_eq!(REMEMBER_PROBES, 4);
        assert_eq!(WANT_PROBES, 12);
        assert_eq!(REPLAYED, 24);
        assert_eq!(BANK_CHECKS, 6);
        assert_eq!(CHUNK_CHARS, 6000);
        assert_eq!(MIN_PROBES, 3);
        assert_eq!(SWAPPED, 2);
        assert_eq!(ROUND_STEPS, 20);
        assert_eq!(MINING_ROUNDS, 4);
        assert_eq!(MINING_STEPS, 40);
        assert_eq!(MINED_WEIGHT, 3);
        assert_eq!(MAX_ROUND_STEPS, 400);
        assert_eq!(ROUNDS, 6);
        assert_eq!(MIN_ROUNDS, 1);
        assert_eq!(REROUTES, 3);
        assert_eq!(KEEP_PROMPTS.len(), 40);
        assert_eq!(PERSONAL_PROMPTS.len(), 8);
        assert_eq!(OTHERS, ["sister", "brother", "mother", "friend"]);
    }

    /// Port-added: the new lesson writer's positional prompt fills match
    /// the upstream wordings and repeat their counts in the right slots.
    #[test]
    fn new_writer_prompts_fill_repeated_slots_and_choose_the_language() {
        let q = questions_for(false, "I like blue.", 12, None);
        assert!(q.starts_with("Here is something you know: \"I like blue.\""));
        assert!(q.contains("Write 12 different short questions"));
        assert!(q.ends_with("Number them 1 to 12, one per line, nothing else."));
        let doc = questions_for(true, "Acme opened in 2010.", 12, None);
        assert!(doc.starts_with("Here is something from a document you were given:"));
        let other = questions_for(true, "Acme opened in 2010.", 8, Some("French"));
        assert!(other.contains("in the language it is written in"));
        assert!(other.contains("Write 8 different"));
        let n = "4";
        let rename = prompted_fill(
            crate::slide_prompts::RENAME_PROMPT,
            crate::slide_prompts::RENAME_PROMPT,
            &["Acme was founded.", "Acme", "Acme", "1. What company was founded?\n"],
            None,
        );
        assert!(rename.contains("\"Acme was founded.\""));
        assert!(rename.contains("about Acme and say \"Acme\""));
        assert!(rename.ends_with("1. What company was founded?\n"));
        let named = crate::slide_language::fill(
            crate::slide_prompts::NAMED_QUESTIONS_PROMPT,
            &["Jo Smith founded Acme.", "12", "Jo Smith", "Jo Smith", "12"],
        );
        assert!(named.contains("Write 12 different short questions about Jo Smith"));
        assert!(named.contains("Every question must contain the words \"Jo Smith\""));
        assert!(named.ends_with("Number them 1 to 12, one per line, nothing else."));
        let _ = n;
    }

    #[test]
    fn parts_and_request_defaults_mirror_the_lesson_shape() {
        let parts = Parts::default();
        assert!(parts.train.is_empty() && parts.held_ex.is_empty() && parts.near.is_empty());
        assert!(parts.think_train.is_empty() && parts.think_held.is_empty());
        assert!(parts.think_twins.is_empty() && parts.think_keep.is_empty());
        assert!(parts.words.is_empty() && parts.named.is_empty());
        assert!(parts.siblings.is_empty() && parts.own.is_empty());
        assert!(!parts.thinks && !parts.document);
        let req = OwnedRequest::default();
        assert!(!req.undo && !req.more && !req.commit && !req.save);
        assert_eq!(req.steps, 0);
        // the plain lesson's steps: round_steps each for every fact, at
        // most max_round_steps
        assert_eq!(MAX_ROUND_STEPS.min(ROUND_STEPS * 3), 60);
        assert_eq!(MAX_ROUND_STEPS.min(ROUND_STEPS * 30), 400);
    }
}
