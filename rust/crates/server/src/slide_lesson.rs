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

pub const PROBES: usize = 8;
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
pub const ROUNDS: u32 = 4;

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
    /// the twins' questions with the answers they had, mined after the
    /// plain change
    pub near: Vec<Check>,
    /// every fourth near miss, never trained on: checked after
    pub aside: Vec<Check>,
    pub seen: usize,
}

/// A fact's questions kept so far: their examples, answers and (for the
/// first few) subjects (upstream slide_lesson.zig:281 Got).
#[derive(Default)]
struct Got {
    pairs: Vec<Example>,
    refs: Vec<Held>,
    subjects: Vec<Option<String>>,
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
    let verdict = ask(
        state,
        None,
        &SAME_PROMPT
            .replace("{q}", question)
            .replace("{a}", before)
            .replace("{b}", reply),
        4,
    )?;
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

/// A near miss kept as the model answers it: three in four trained on
/// and mined, every fourth only checked after (upstream slide_lesson
/// .zig:272 steady — the example is built inside, so the aside branch
/// builds none).
fn steady(
    state: &AppState,
    parts: &mut Parts,
    q: String,
    answer: String,
    end: &[u32],
) -> Result<(), crate::errors::Refused> {
    parts.seen += 1;
    if parts.seen % 4 == 0 {
        parts.aside.push(Check {
            question: q,
            before: answer,
            ..Check::default()
        });
        return Ok(());
    }
    parts.twins.push(example(state, None, &q, &answer, end)?);
    parts.near.push(Check {
        question: q,
        before: answer,
        ..Check::default()
    });
    Ok(())
}

/// A question kept with the answer the model gives it from the fact,
/// unless it gives that answer away or misses it (upstream
/// slide_lesson.zig:288 take).
fn take(
    state: &AppState,
    got: &mut Got,
    fact: &str,
    f: usize,
    q: &str,
    end: &[u32],
    language: Option<&str>,
) -> Result<(), crate::errors::Refused> {
    if crate::slide_words::yes_no(q) && crate::slide_words::tells(fact, "", "", q) {
        crate::log::line(&format!(
            "slide: \"{q}\" asks yes or no about the fact itself, so it is dropped"
        ));
        return Ok(());
    }
    if !crate::slide_words::first_person(q) || !crate::slide_words::same_script(fact, q) {
        crate::log::line(&format!(
            "slide: \"{q}\" is not the user asking about themselves in the fact's language, so it is dropped"
        ));
        return Ok(());
    }
    if got.refs.iter().any(|r| r.question == q) {
        return Ok(());
    }
    let answer_prompt = prompted(
        ANSWER_PROMPT,
        ANSWER_OTHER,
        &[("fact", fact), ("q", q)],
        language,
    );
    let reply = ask(state, None, &answer_prompt, 48)?;
    let Some(answer) = crate::slide_words::clean(&reply.content) else {
        crate::log::line(&format!("slide: answer dropped for {q}: {}", reply.content));
        return Ok(());
    };
    if !crate::slide_words::asks(fact, q, &answer) {
        crate::log::line(&format!(
            "slide: \"{q}\" brings back no word of the fact it lacks, so it is dropped"
        ));
        return Ok(());
    }
    got.pairs.push(example(state, None, q, &answer, end)?);
    let subject = if got.refs.len() < SWAPPED {
        subject_of(state, q)?
    } else {
        None
    };
    got.refs.push(Held {
        question: q.to_string(),
        answer: answer.clone(),
        fact: f,
        short: answer,
        ..Held::default()
    });
    got.subjects.push(subject);
    Ok(())
}

/// One fact's part: its questions and answers (two held out), and twins
/// about other things as the model answers them (upstream slide_lesson
/// .zig:315 factLesson). The `kept` list returns the trained near
/// misses in order, which the final log names.
fn fact_lesson(
    state: &AppState,
    parts: &mut Parts,
    fact: &str,
    f: usize,
    end: &[u32],
    language: Option<&str>,
) -> Result<(bool, Vec<String>), crate::errors::Refused> {
    let asked_prompt = prompted(
        QUESTIONS_PROMPT,
        QUESTIONS_OTHER,
        &[("fact", fact), ("n", &PROBES.to_string())],
        language,
    );
    let asked = ask(state, None, &asked_prompt, 32 * PROBES as i64)?;
    let qs = crate::slide_words::questions(&asked.content, PROBES);
    let mut got = Got::default();
    for q in &qs {
        take(state, &mut got, fact, f, q, end, language)?;
    }
    // the kept questions asked again as "Do you remember...?", which the
    // model otherwise refuses
    let mut plain = String::new();
    for (i, r) in got.refs.iter().take(REMEMBER_PROBES).enumerate() {
        plain.push_str(&format!("{}. {}\n", i + 1, r.question));
    }
    if !plain.is_empty() {
        let again_prompt = prompted(REMEMBER_PROMPT, REMEMBER_OTHER, &[("lines", &plain)], language);
        let again = ask(state, None, &again_prompt, 32 * REMEMBER_PROBES as i64)?;
        for q in crate::slide_words::questions(&again.content, REMEMBER_PROBES) {
            if crate::slide_words::first_person(&q) {
                take(state, &mut got, fact, f, &q, end, language)?;
            } else {
                crate::log::line(&format!(
                    "slide: \"{q}\" is no longer the user's question, so it is dropped"
                ));
            }
        }
    }
    // all questions and answers together: a near miss gives the fact
    // away only by an answer word no question says
    let asked_all = got
        .refs
        .iter()
        .map(|r| r.question.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let answered_all = got
        .refs
        .iter()
        .map(|r| r.answer.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    crate::log::line(&format!(
        "slide: {} questions kept for: {} ({})",
        got.refs.len(),
        fact,
        got.refs
            .iter()
            .map(|r| r.question.as_str())
            .collect::<Vec<_>>()
            .join(" | ")
    ));
    if qs.len() < MIN_PROBES {
        crate::log::line(&format!("slide: the questions came back as: {}", asked.content));
    }
    if got.pairs.len() < MIN_PROBES {
        return Ok((false, Vec::new()));
    }
    parts.all.extend(got.refs.iter().cloned());
    // wordings the lesson never trains on, asked after each round: more
    // sampled questions, filtered to ones not kept and in the fact's
    // speaker's voice (upstream probes through routerData)
    let extra_prompt = QUESTIONS_PROMPT
        .replace("{fact}", fact)
        .replace("{n}", "4");
    if let Ok(reply) = crate::slide_ask::ask_base_at(state, None, &extra_prompt, 128, 0.9) {
        for q in crate::slide_words::questions(&reply.content, 4) {
            if got.refs.iter().any(|r| r.question == q)
                || parts.probes.iter().any(|p| p.question == q)
            {
                continue;
            }
            if !crate::slide_words::first_person(&q)
                || !crate::slide_words::same_script(fact, &q)
            {
                continue;
            }
            let note = crate::slide_prompts::TOLD_NOTE.replace("{s}", fact);
            let short = crate::slide_take::short_answer(state, &note, &q).unwrap_or_default();
            if !short.is_empty()
                && crate::slide_recall_input::contains_ignore_case(&q, &short)
            {
                continue;
            }
            parts.probes.push(Held {
                question: q,
                answer: fact.to_string(),
                fact: f,
                short,
                ..Held::default()
            });
        }
    }
    // two held out, one from the middle and the last, so every way of
    // asking is also learned
    let n = got.pairs.len();
    for (i, (ex, r)) in got.pairs.iter().zip(got.refs.iter()).enumerate() {
        if i == n / 2 || i == n - 1 {
            parts.held_ex.push(ex.clone());
            parts.held.push(r.clone());
        } else {
            parts.train.push(ex.clone());
        }
    }
    let mut kept: Vec<String> = Vec::new();
    // twins of each question about something else, kept as the model
    // answers them now
    let mut numbered = String::new();
    for (i, r) in got.refs.iter().take(PROBES).enumerate() {
        numbered.push_str(&format!("{}. {}\n", i + 1, r.question));
    }
    let twins_prompt = prompted(TWINS_PROMPT, TWINS_OTHER, &[("lines", &numbered)], language);
    let asked_twins = ask(state, None, &twins_prompt, 64 * PROBES as i64)?;
    for q in crate::slide_words::questions(&asked_twins.content, 2 * PROBES) {
        if crate::slide_words::gives(fact, &asked_all, &answered_all, &q)
            || answered(state, fact, &q)?
        {
            continue;
        }
        let Some(answer) = crate::slide_words::clean(&ask(state, None, &q, 48)?.content) else {
            continue;
        };
        steady(state, parts, q.clone(), answer, end)?;
        kept.push(q);
    }
    // the same question about others of its subject's kind
    for (r, subject) in got
        .refs
        .iter()
        .take(SWAPPED)
        .zip(got.subjects.iter().take(SWAPPED))
    {
        let Some(subject) = subject else { continue };
        for twin in kinds_of(state, &r.question, subject)? {
            if crate::slide_words::gives(fact, &asked_all, &answered_all, &twin)
                || answered(state, fact, &twin)?
            {
                continue;
            }
            let Some(answer) = crate::slide_words::clean(&ask(state, None, &twin, 48)?.content)
            else {
                continue;
            };
            steady(state, parts, twin.clone(), answer, end)?;
            kept.push(twin);
        }
    }
    // other questions about the same person or thing, which this fact
    // must leave as they are
    let besides_prompt = prompted(
        BESIDES_PROMPT,
        BESIDES_OTHER,
        &[("fact", fact), ("n", &BESIDES.to_string())],
        language,
    );
    let asked_besides = ask(state, None, &besides_prompt, 32 * BESIDES as i64)?;
    for q in crate::slide_words::questions(&asked_besides.content, BESIDES) {
        if !crate::slide_words::first_person(&q)
            || crate::slide_words::gives(fact, &asked_all, &answered_all, &q)
            || answered(state, fact, &q)?
        {
            continue;
        }
        let Some(answer) = crate::slide_words::clean(&ask(state, None, &q, 48)?.content) else {
            continue;
        };
        steady(state, parts, q.clone(), answer, end)?;
        kept.push(q);
    }
    // each question asked of the model itself instead, which no fact the
    // user tells answers
    for r in &got.refs {
        let Some(own) = crate::slide_words::addressed(&r.question) else {
            continue;
        };
        let Some(answer) = crate::slide_words::clean(&ask(state, None, &own, 48)?.content) else {
            continue;
        };
        steady(state, parts, own.clone(), answer, end)?;
        kept.push(own);
    }
    // each question about someone the user knows instead, which a fact
    // about the user leaves unanswered
    for (i, r) in got.refs.iter().enumerate() {
        for j in [i, i + 1] {
            let Some(other) = crate::slide_words::about(&r.question, OTHERS[j % OTHERS.len()])
            else {
                continue;
            };
            if crate::slide_words::gives(fact, &asked_all, &answered_all, &other) {
                continue;
            }
            let Some(answer) = crate::slide_words::clean(&ask(state, None, &other, 48)?.content)
            else {
                continue;
            };
            steady(state, parts, other.clone(), answer, end)?;
            kept.push(other);
        }
    }
    crate::log::line(&format!(
        "slide: near misses kept steady: {}",
        kept.join(" | ")
    ));
    Ok((true, kept))
}

/// One lesson for all the facts `told` (kept`[f]`: fact f brought back
/// enough clean answers to be in it), or None (upstream slide_lesson
/// .zig:215 lesson).
pub fn lesson(
    state: &AppState,
    teacher: &mut Teacher,
    told: &[String],
    kept: &mut [bool],
) -> Result<Option<Plan>, crate::errors::Refused> {
    let end = turn_end(state, teacher)?;
    let mut parts = Parts::default();
    let mut count = 0u32;
    let language = language_of(state, &told[0])?;
    for (f, (fact, k)) in told.iter().zip(kept.iter_mut()).enumerate() {
        let (in_it, _) = fact_lesson(state, &mut parts, fact, f, &end, language.as_deref())?;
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
    let mut stale = crate::slide_teacher::Stale::default();
    teacher.lessons += 1;
    for (i, q) in PERSONAL_PROMPTS.iter().enumerate() {
        if answered_by_any(state, told, kept, q)? {
            continue;
        }
        let reply = ask(state, None, q, CHECK_TOKENS)?;
        if held_back(teacher.lessons, i) {
            checks.push(Check {
                question: q.to_string(),
                before: reply.content,
                ..Check::default()
            });
        } else {
            keep.push(example(state, None, q, &reply.content, &ending(&reply, &end))?);
        }
    }
    for (i, (ex, q)) in keep_examples(state, teacher, &end)?
        .iter()
        .zip(KEEP_PROMPTS.iter())
        .enumerate()
    {
        if !crate::slide_words::to_model(q) && answered_by_any(state, told, kept, q)? {
            stale.keep.push(i);
            continue;
        }
        keep.push(ex.clone());
    }
    // the personal bank as first answered, some held back to check,
    // except what a fact answers (upstream lesson's bankAnswers loop)
    let nth = teacher.nth();
    for (i, b) in crate::slide_teacher::bank_answers(state, teacher, &end)?
        .iter()
        .enumerate()
    {
        if answered_by_any(state, told, kept, &b.question)? {
            stale.bank.push(i);
            continue;
        }
        if (i + nth) % 6 == 0 {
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
    if let Some(l) = match &language {
        Some(name) => local(state, teacher, name, &end)?,
        None => None,
    } {
        for (i, q) in l.personal.iter().enumerate() {
            if answered_by_any(state, told, kept, q)? {
                continue;
            }
            let reply = ask(state, None, q, CHECK_TOKENS)?;
            if held_back(teacher.lessons, i) {
                checks.push(Check {
                    question: q.clone(),
                    before: reply.content,
                    ..Check::default()
                });
            } else {
                keep.push(example(state, None, q, &reply.content, &ending(&reply, &end))?);
            }
        }
        keep.extend(l.keep);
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
    let request = OwnedRequest {
        train: parts.train.clone(),
        held: parts.held_ex.clone(),
        near: parts.twins.clone(),
        keep,
        undo: false,
        steps,
        more: false,
        commit: false,
        save: false,
        ..OwnedRequest::default()
    };
    let mut full = request.clone();
    full.asked = parts.asked.clone();
    full.unasked = parts.unasked.clone();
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
        thinks: false,
        document: false,
        stale,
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
        assert_eq!(PROBES, 8);
        assert_eq!(BESIDES, 6);
        assert_eq!(REMEMBER_PROBES, 4);
        assert_eq!(CHUNK_CHARS, 6000);
        assert_eq!(MIN_PROBES, 3);
        assert_eq!(SWAPPED, 2);
        assert_eq!(ROUND_STEPS, 20);
        assert_eq!(MINING_ROUNDS, 4);
        assert_eq!(MINING_STEPS, 40);
        assert_eq!(MINED_WEIGHT, 3);
        assert_eq!(MAX_ROUND_STEPS, 400);
        assert_eq!(ROUNDS, 4);
        assert_eq!(KEEP_PROMPTS.len(), 40);
        assert_eq!(PERSONAL_PROMPTS.len(), 8);
        assert_eq!(OTHERS, ["sister", "brother", "mother", "friend"]);
    }

    #[test]
    fn parts_and_request_defaults_mirror_the_lesson_shape() {
        let parts = Parts::default();
        assert!(parts.train.is_empty() && parts.held_ex.is_empty() && parts.near.is_empty());
        let req = OwnedRequest::default();
        assert!(!req.undo && !req.more && !req.commit && !req.save);
        assert_eq!(req.steps, 0);
        // the plain lesson's steps: round_steps each for every fact, at
        // most max_round_steps
        assert_eq!(MAX_ROUND_STEPS.min(ROUND_STEPS * 3), 60);
        assert_eq!(MAX_ROUND_STEPS.min(ROUND_STEPS * 30), 400);
    }
}
