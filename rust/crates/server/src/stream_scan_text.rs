//! A long synthetic reply for the stream scan benchmark: word tokens, a close
//! token and each family's tool call.
//!
//! Port of `zig/src/server/stream_scan_text.zig` (229 lines, 1 test). The Zig
//! `model_text.Text` fake and `KimiText` synthetic tokenizer are represented by
//! the self-contained [`Text`] here: bytes as tokens, `` as one token, the
//! word vocabulary, and Kimi's added-token controls. The deterministic
//! splitmix64 PRNG stands in for Zig's `std.Random.DefaultPrng(0x7f3a)`;
//! only determinism of the generated word choices matters, not matching Zig's
//! exact xoshiro stream.

/// `` as one token. Upstream: `stream_scan_text.zig:8  pub const think_end`.
pub const THINK_END: u32 = 900;
/// The plain end token. Upstream: `stream_scan_text.zig:9  pub const eos`.
pub const EOS: u32 = 901;
/// The close marker's text. Upstream: the `think_end` piece at line 44.
pub const THINK_END_TEXT: &str = "";
const WORD0: u32 = 1000;

/// Reasoning and prose words, about 4.7 bytes each; two hold a `<` as code in
/// reasoning does. Upstream: `stream_scan_text.zig:13  const words`.
pub const WORDS: [&str; 40] = [
    " the", " model", " should", " check", " whether", " value", " is", " a", " list", ",",
    ".", " we", " need", " to", " return", " it", " first", " then", " call", " write",
    " file", " so", " that", " each", " line", " ends", " in", " x", " +", " 1",
    " Vec<u8>", " a<b", " if", " not", " and", "\n", " because", " length", " of", " output",
];

/// The words a tool value is written in: no newline, quote, backslash or `<`.
/// Upstream: `stream_scan_text.zig:20  const value_words`.
pub const VALUE_WORDS: [&str; 10] = [
    " alpha", " beta", " gamma", " delta", " notes", " line", " one", " two", " end", ".",
];

/// Each phase's first word, without the leading space. Upstream: `stream_scan_text.zig:22  const leads`.
pub const LEADS: [&str; 3] = ["Plan", "Sure", "Begin"];

const WORDS_LEN: usize = WORDS.len();
const VALUE_LEN: usize = VALUE_WORDS.len();
/// Total vocabulary pieces. Upstream: `stream_scan_text.zig:23  const vocab`.
pub const VOCAB_LEN: usize = WORDS_LEN + VALUE_LEN + LEADS.len();

fn vocab_word(k: usize) -> &'static str {
    if k < WORDS_LEN {
        WORDS[k]
    } else if k < WORDS_LEN + VALUE_LEN {
        VALUE_WORDS[k - WORDS_LEN]
    } else {
        LEADS[k - WORDS_LEN - VALUE_LEN]
    }
}

/// The tool-call families the reply generator writes. Upstream: `stream_scan_text.zig:25  pub const Family`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Qwen,
    Glm,
    Dsml,
    Kimi,
    None,
}

/// The reply's token counts: reasoning, prose and the words of the tool value.
/// Upstream: `stream_scan_text.zig:28  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub reasoning: usize,
    pub content: usize,
    pub value: usize,
}

/// The reply's tokens, where each phase ends (in tokens and in its own bytes).
/// Upstream: `stream_scan_text.zig:31  pub const Reply`.
#[derive(Clone, Debug)]
pub struct Reply {
    pub ids: Vec<u32>,
    pub reasoning_ends: Vec<usize>,
    pub content_ends: Vec<usize>,
    pub value_ends: Vec<usize>,
    pub content_from: usize,
    pub value_from: usize,
    pub reasoning: String,
    pub content: String,
    pub value: String,
}

const SPECIAL_NAMES: [&str; 4] = ["<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"];
const SPECIAL_BASE: u32 = 256 + VOCAB_LEN as u32;
const RESERVED_FIRST: u32 = SPECIAL_BASE + 4;

/// The synthetic model text: byte tokens, the close token and the word
/// vocabulary; Kimi mode also maps the vocabulary at 256 and knows the four
/// named controls plus 256 reserved specials. Upstream: `stream_scan_text.zig:44  pub const Text`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Text {
    kimi: bool,
}

impl Text {
    /// Plain byte tokenizer (`Text` in upstream). Upstream: `stream_scan_text.zig:44`.
    pub fn plain() -> Text {
        Text { kimi: false }
    }

    /// Synthetic Kimi tokenizer with the same words as tokens and its controls.
    /// Upstream: `stream_scan_text.zig:107  pub fn kimi`.
    pub fn kimi() -> Text {
        Text { kimi: true }
    }

    /// Encode text as bytes, or Kimi controls as their special ids.
    /// Upstream: `stream_scan_text.zig:63  fn encode`.
    pub fn encode(&self, input: &str) -> Vec<u32> {
        if !self.kimi {
            return input.bytes().map(u32::from).collect();
        }
        let bytes = input.as_bytes();
        let mut ids = Vec::new();
        let mut i = 0usize;
        'outer: while i < bytes.len() {
            for (n, name) in SPECIAL_NAMES.iter().enumerate() {
                if bytes[i..].starts_with(name.as_bytes()) {
                    ids.push(SPECIAL_BASE + n as u32);
                    i += name.len();
                    continue 'outer;
                }
            }
            ids.push(u32::from(bytes[i]));
            i += 1;
        }
        ids
    }

    fn push_piece(&self, id: u32, out: &mut Vec<u8>) {
        if id < 256 {
            out.push(id as u8);
            return;
        }
        if self.kimi {
            if id < 256 + VOCAB_LEN as u32 {
                out.extend_from_slice(vocab_word((id - 256) as usize).as_bytes());
            } else if (SPECIAL_BASE..SPECIAL_BASE + 4).contains(&id) {
                out.extend_from_slice(SPECIAL_NAMES[(id - SPECIAL_BASE) as usize].as_bytes());
            } else if (RESERVED_FIRST..RESERVED_FIRST + 256).contains(&id) {
                out.extend_from_slice(format!("<|reserved_token_{id}|>").as_bytes());
            }
        } else if id == THINK_END {
            out.extend_from_slice(THINK_END_TEXT.as_bytes());
        } else if (WORD0..WORD0 + VOCAB_LEN as u32).contains(&id) {
            out.extend_from_slice(vocab_word((id - WORD0) as usize).as_bytes());
        }
    }

    /// Decode ids to text, lossily converting any invalid UTF-8 bytes.
    /// Upstream: `stream_scan_text.zig:70  fn decode`.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = Vec::new();
        for &id in ids {
            self.push_piece(id, &mut out);
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// One token's bytes. Upstream: `stream_scan_text.zig:44  fn piece`.
    pub fn piece(&self, id: u32) -> Vec<u8> {
        let mut out = Vec::new();
        self.push_piece(id, &mut out);
        out
    }

    /// The id of a named token, when known. Upstream: `stream_scan_text.zig:79  fn tokenId`.
    pub fn token_id(&self, p: &str) -> Option<u32> {
        if self.kimi {
            if let Some(i) = SPECIAL_NAMES.iter().position(|&n| n == p) {
                return Some(SPECIAL_BASE + i as u32);
            }
            return (0..VOCAB_LEN)
                .find(|&k| vocab_word(k) == p)
                .map(|k| 256 + k as u32);
        }
        if p == THINK_END_TEXT {
            Some(THINK_END)
        } else {
            None
        }
    }

    /// A token's string. Upstream: `stream_scan_text.zig:82  fn tokenString`.
    pub fn token_string(&self, id: u32) -> String {
        self.decode(&[id])
    }

    /// A token's raw bytes. Upstream: `stream_scan_text.zig:85  fn tokenBytes`.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        self.piece(id)
    }

    /// Vocabulary size. Upstream: `stream_scan_text.zig:88  fn vocabSize`.
    pub fn vocab_size(&self) -> u32 {
        if self.kimi {
            SPECIAL_BASE + 256
        } else {
            WORD0 + VOCAB_LEN as u32
        }
    }

    /// End token ids. Upstream: `stream_scan_text.zig:91  fn eosIds`.
    pub fn eos_ids(&self) -> &'static [u32] {
        const PLAIN: [u32; 1] = [EOS];
        const KIMI: [u32; 1] = [SPECIAL_BASE + 3];
        if self.kimi {
            &KIMI
        } else {
            &PLAIN
        }
    }
}

/// Deterministic splitmix64 generator standing in for Zig `DefaultPrng(0x7f3a)`.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// The token that writes `vocab[k]` in this family's text. Upstream: `stream_scan_text.zig:138  fn wordId`.
fn word_id(family: Family, k: usize) -> u32 {
    k as u32
        + if family == Family::Kimi {
            256
        } else {
            WORD0
        }
}

struct Builder<'a> {
    family: Family,
    kimi_text: Option<&'a Text>,
    ids: Vec<u32>,
}

impl Builder<'_> {
    /// Markup: bytes as tokens, or Kimi's controls as its own tokens.
    /// Upstream: `stream_scan_text.zig:150  fn markup`.
    fn markup(&mut self, s: &str) {
        if let Some(t) = self.kimi_text {
            self.ids.extend(t.encode(s));
        } else {
            self.ids.extend(s.bytes().map(u32::from));
        }
    }

    /// Lead then `n - 1` words picked by `rng`, one token each.
    /// Upstream: `stream_scan_text.zig:156  fn run`.
    fn run(
        &mut self,
        rng: &mut Rng,
        n: usize,
        value: bool,
        lead: usize,
        ends: &mut Vec<usize>,
        bytes: &mut String,
    ) {
        for i in 0..n {
            let k = if i == 0 {
                WORDS_LEN + VALUE_LEN + lead
            } else if value {
                WORDS_LEN + rng.below(VALUE_LEN)
            } else {
                rng.below(WORDS_LEN)
            };
            self.ids.push(word_id(self.family, k));
            bytes.push_str(vocab_word(k));
            ends.push(bytes.len());
        }
    }
}

/// Reasoning, its close, prose, then one write_file call in the family's
/// markup (`None`: prose only). Upstream: `stream_scan_text.zig:166  pub fn reply`.
pub fn reply(family: Family, shape: Shape, kimi_text: Option<&Text>) -> Reply {
    let mut rng = Rng::new(0x7f3a);
    let mut b = Builder {
        family,
        kimi_text,
        ids: Vec::new(),
    };
    let mut r_ends = Vec::new();
    let mut c_ends = Vec::new();
    let mut v_ends = Vec::new();
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut value = String::new();
    b.run(&mut rng, shape.reasoning, false, 0, &mut r_ends, &mut reasoning);
    if family == Family::Kimi {
        b.markup("<|close|>think<|sep|><|open|>response<|sep|>");
    } else {
        b.ids.push(THINK_END);
        b.markup("\n\n");
    }
    let content_from = b.ids.len();
    b.run(&mut rng, shape.content, false, 1, &mut c_ends, &mut content);
    match family {
        Family::None | Family::Kimi => {}
        Family::Qwen => b.markup(
            "\n\n<tool_call>\n<function=write_file>\n<parameter=path>\nnotes.txt\n</parameter>\n<parameter=content>\n",
        ),
        Family::Glm => b.markup(
            "\n\n<tool_call>write_file<arg_key>path</arg_key><arg_value>notes.txt</arg_value><arg_key>content</arg_key><arg_value>",
        ),
        Family::Dsml => b.markup(
            "\n\n<\u{ff5c}DSML\u{ff5c}tool_calls>\n<\u{ff5c}DSML\u{ff5c}invoke name=\"write_file\">\n<\u{ff5c}DSML\u{ff5c}parameter name=\"path\" string=\"true\">notes.txt</\u{ff5c}DSML\u{ff5c}parameter>\n<\u{ff5c}DSML\u{ff5c}parameter name=\"content\" string=\"true\">",
        ),
    }
    if family == Family::Kimi {
        b.markup("<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"write_file\" index=\"1\"<|sep|><|open|>argument key=\"path\" type=\"string\"<|sep|>notes.txt<|close|>argument<|sep|><|open|>argument key=\"content\" type=\"string\"<|sep|>");
    }
    let value_from = b.ids.len();
    if family != Family::None {
        b.run(&mut rng, shape.value, true, 2, &mut v_ends, &mut value);
    }
    match family {
        Family::None => {}
        Family::Qwen => b.markup("\n</parameter>\n</function>\n</tool_call>"),
        Family::Glm => b.markup("</arg_value></tool_call>"),
        Family::Dsml => b.markup(
            "</\u{ff5c}DSML\u{ff5c}parameter>\n</\u{ff5c}DSML\u{ff5c}invoke>\n</\u{ff5c}DSML\u{ff5c}tool_calls>",
        ),
        Family::Kimi => b.markup(
            "<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>",
        ),
    }
    if family == Family::Kimi {
        b.markup("<|end_of_msg|>");
    } else {
        b.ids.push(EOS);
    }
    Reply {
        ids: b.ids,
        reasoning_ends: r_ends,
        content_ends: c_ends,
        value_ends: v_ends,
        content_from,
        value_from,
        reasoning,
        content,
        value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `stream_scan_text.zig:213  test "stream scan bench: the reply decodes to its phases, one token a word, Kimi's too"`.
    #[test]
    fn stream_scan_bench_the_reply_decodes_to_its_phases_one_token_a_word_kimis_too() {
        let plain = Text::plain();
        let r = reply(
            Family::Qwen,
            Shape {
                reasoning: 40,
                content: 10,
                value: 10,
            },
            None,
        );
        let whole = plain.decode(&r.ids);
        assert!(whole.starts_with(&r.reasoning));
        let mid = format!("\n\n{}\n\n<tool_call>", r.content);
        assert!(whole.contains(&mid));
        let body = format!("<parameter=content>\n{}\n</parameter>", r.value);
        assert!(whole.contains(&body));
        let k = Text::kimi();
        let kr = reply(
            Family::Kimi,
            Shape {
                reasoning: 40,
                content: 10,
                value: 10,
            },
            Some(&k),
        );
        assert_eq!(kr.reasoning_ends.len(), 40);
        assert_eq!(r.content_from, 40 + 3); // reasoning, `` and two newlines
        assert_eq!(k.decode(&kr.ids[..40]), kr.reasoning);
    }

    /// Port-added: every family writes its own markup and `None` writes no call.
    #[test]
    fn port_added_reply_generates_each_family_with_its_markup_and_no_tools_has_none() {
        let plain = Text::plain();
        for family in [Family::Qwen, Family::Glm, Family::Dsml] {
            let r = reply(
                family,
                Shape {
                    reasoning: 3,
                    content: 2,
                    value: 2,
                },
                None,
            );
            let whole = plain.decode(&r.ids);
            assert!(whole.starts_with(&r.reasoning));
            assert!(whole.contains("write_file"));
            assert!(whole.contains(&r.value));
            assert!(r.content_from < r.value_from);
        }
        let none = reply(
            Family::None,
            Shape {
                reasoning: 3,
                content: 2,
                value: 2,
            },
            None,
        );
        let whole = plain.decode(&none.ids);
        assert!(none.value.is_empty());
        assert!(none.value_ends.is_empty());
        assert_eq!(none.value_from + 1, none.ids.len());
        assert!(!whole.contains("write_file"));
        let k = Text::kimi();
        let kr = reply(
            Family::Kimi,
            Shape {
                reasoning: 3,
                content: 2,
                value: 2,
            },
            Some(&k),
        );
        let ktext = k.decode(&kr.ids);
        assert!(ktext.contains("<|open|>tools<|sep|>"));
        assert!(ktext.contains("write_file"));
        assert!(kr.ids.contains(&(SPECIAL_BASE + 3)));
        assert_eq!(k.token_id("<|sep|>"), Some(SPECIAL_BASE + 2));
        assert_eq!(k.vocab_size(), SPECIAL_BASE + 256);
        assert_eq!(k.eos_ids(), &[SPECIAL_BASE + 3]);
        assert_eq!(plain.vocab_size(), WORD0 + VOCAB_LEN as u32);
        assert_eq!(plain.eos_ids(), &[EOS]);
        assert_eq!(plain.token_id(THINK_END_TEXT), Some(THINK_END));
        assert_eq!(plain.token_bytes(THINK_END), THINK_END_TEXT.as_bytes());
        assert_eq!(plain.token_string(WORD0 + 1), WORDS[1]);
    }
}
