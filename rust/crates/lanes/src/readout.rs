//! Readout requests: an answer the backend computes from a prompt's
//! final-norm rows into request-owned BF16 logits.
//!
//! Port of `zig/src/core/lanes/readout.zig` (71 lines). The document
//! (`engine`/`request`) becomes the [`Engine`] and [`Request`] traits, and
//! every refusal is one variant of [`ReadoutError`] so a caller can branch on
//! it (rust-errors: the enum is the internal closed set).

/// The readout kinds the head computes (upstream readout.zig:4 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    JointSchema,
}

/// Question type ids the joint schema head knows: noul 0, choice 1, score 2.
pub const TYPES: u8 = 3;

/// What an engine's readouts take: the kinds it computes and the bounds its
/// memory plan holds (upstream readout.zig:10 Info).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info<'a> {
    pub kinds: &'a [Kind],
    pub max_rows: u32,
    pub max_questions: u32,
    pub max_options: u32,
}

impl Default for Info<'_> {
    fn default() -> Info<'static> {
        Info {
            kinds: &[Kind::JointSchema],
            max_rows: 0,
            max_questions: 0,
            max_options: 0,
        }
    }
}

/// The readout refusals (upstream's error set, one variant each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadoutError {
    UnsupportedReadoutKind,
    InvalidReadoutPrompt,
    InvalidReadoutQuestions,
    InvalidReadoutOptions,
    InvalidReadoutLogits,
    InvalidReadoutSpan,
    UnknownReadoutType,
    InvalidReadoutGroups,
    ReadoutOutputAliasesInput,
    ReadoutsUnsupported,
    NotAReadout,
    ReadoutGenerates,
}

impl std::fmt::Display for ReadoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ReadoutError::UnsupportedReadoutKind => "UnsupportedReadoutKind",
            ReadoutError::InvalidReadoutPrompt => "InvalidReadoutPrompt",
            ReadoutError::InvalidReadoutQuestions => "InvalidReadoutQuestions",
            ReadoutError::InvalidReadoutOptions => "InvalidReadoutOptions",
            ReadoutError::InvalidReadoutLogits => "InvalidReadoutLogits",
            ReadoutError::InvalidReadoutSpan => "InvalidReadoutSpan",
            ReadoutError::UnknownReadoutType => "UnknownReadoutType",
            ReadoutError::InvalidReadoutGroups => "InvalidReadoutGroups",
            ReadoutError::ReadoutOutputAliasesInput => "ReadoutOutputAliasesInput",
            ReadoutError::ReadoutsUnsupported => "ReadoutsUnsupported",
            ReadoutError::NotAReadout => "NotAReadout",
            ReadoutError::ReadoutGenerates => "ReadoutGenerates",
        })
    }
}

impl std::error::Error for ReadoutError {}

/// One readout: token spans [start, end) of the prompt, each option's
/// question, and one logit out per option (upstream readout.zig:18 Spec).
pub struct Spec<'a> {
    pub kind: Kind,
    pub question_spans: &'a [[u32; 2]],
    pub question_types: &'a [u8],
    pub option_spans: &'a [[u32; 2]],
    pub option_question: &'a [u16],
    /// BF16 bits, in option order; borrowed until the request finishes
    pub logits: &'a mut [u16],
}

/// Whether `a` and `b` share a byte (the port's generic form of the erased
/// pointer comparison).
fn overlaps<T, U>(a: &[T], b: &[U]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let ap = a.as_ptr() as usize;
    let bp = b.as_ptr() as usize;
    let alen = std::mem::size_of_val(a);
    let blen = std::mem::size_of_val(b);
    if ap <= bp {
        bp - ap < alen
    } else {
        ap - bp < blen
    }
}

/// Whether the span is a nonempty run inside `len`.
fn inside(span: [u32; 2], len: usize) -> bool {
    span[0] < span[1] && span[1] as usize <= len
}

impl Spec<'_> {
    /// The spec fits the surface: a served kind, a prompt inside the bounds, the question and
    /// option lists sized and grouped, spans inside the prompt, known types, and no
    /// logits aliasing an input (upstream readout.zig:26 validate).
    pub fn validate(
        &self,
        info: Info<'_>,
        prompt: &[u32],
        context: u32,
    ) -> Result<(), ReadoutError> {
        if !info.kinds.contains(&self.kind) {
            return Err(ReadoutError::UnsupportedReadoutKind);
        }
        if info.max_rows == 0
            || info.max_questions == 0
            || info.max_options == 0
            || prompt.is_empty()
            || prompt.len() > info.max_rows as usize
            || (context > 0 && prompt.len() > context as usize)
        {
            return Err(ReadoutError::InvalidReadoutPrompt);
        }
        let q = self.question_spans.len();
        let o = self.option_spans.len();
        if q == 0 || q > info.max_questions as usize || self.question_types.len() != q {
            return Err(ReadoutError::InvalidReadoutQuestions);
        }
        if o == 0 || o > info.max_options as usize || self.option_question.len() != o {
            return Err(ReadoutError::InvalidReadoutOptions);
        }
        if self.logits.len() != o {
            return Err(ReadoutError::InvalidReadoutLogits);
        }
        for span in self.question_spans.iter().chain(self.option_spans) {
            if !inside(*span, prompt.len()) {
                return Err(ReadoutError::InvalidReadoutSpan);
            }
        }
        for t in self.question_types {
            if *t >= TYPES {
                return Err(ReadoutError::UnknownReadoutType);
            }
        }
        // each question in turn owns one non-empty run of options: the ids
        // go 0, 1, ... q - 1, never back
        let mut next: usize = 0;
        for (j, k) in self.option_question.iter().enumerate() {
            if j > 0 && *k == self.option_question[j - 1] {
                continue;
            }
            if *k as usize != next {
                return Err(ReadoutError::InvalidReadoutGroups);
            }
            next += 1;
        }
        if next != q {
            return Err(ReadoutError::InvalidReadoutGroups);
        }
        // the logits' bytes against every input slice
        if overlaps(self.logits, prompt)
            || overlaps(self.logits, self.question_spans)
            || overlaps(self.logits, self.question_types)
            || overlaps(self.logits, self.option_spans)
            || overlaps(self.logits, self.option_question)
        {
            return Err(ReadoutError::ReadoutOutputAliasesInput);
        }
        Ok(())
    }
}

/// The engine facts `admit` reads (upstream's `engine` fields).
pub trait Engine {
    fn readouts(&self) -> Option<Info<'_>>;
    fn context_window(&self) -> u32;
    fn text_generation(&self) -> bool;
}

/// The request fields `admit` reads (upstream's `request` fields).
pub trait Request<'a> {
    fn readout(&self) -> Option<&'a Spec<'a>>;
    fn embedding(&self) -> bool;
    fn max_tokens(&self) -> u32;
    fn drafts(&self) -> bool;
    fn sampling(&self) -> bool;
    fn structure(&self) -> bool;
    fn logprobs(&self) -> bool;
    fn prompt_logprobs(&self) -> bool;
    fn images(&self) -> usize;
    fn decode_spans(&self) -> usize;
    fn prompt(&self) -> &[u32];
}

/// A readout request's own fields: nothing generated, drafted, sampled,
/// constrained or shown; then its spec (upstream readout.zig:53 admit).
pub fn admit<E: Engine, R: Request<'static>>(engine: &E, request: &R) -> Result<(), ReadoutError> {
    let Some(cap) = engine.readouts() else {
        return Err(ReadoutError::ReadoutsUnsupported);
    };
    let Some(spec) = request.readout() else {
        return Err(ReadoutError::NotAReadout);
    };
    if engine.text_generation()
        || request.embedding()
        || request.max_tokens() != 0
        || request.drafts()
        || request.sampling()
        || request.structure()
        || request.logprobs()
        || request.prompt_logprobs()
        || request.images() != 0
        || request.decode_spans() != 0
    {
        return Err(ReadoutError::ReadoutGenerates);
    }
    spec.validate(cap, request.prompt(), engine.context_window())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_well_formed_readout_validates_and_each_refusal_names_its_rule() {
        let info = Info {
            kinds: &[Kind::JointSchema],
            max_rows: 16,
            max_questions: 2,
            max_options: 4,
        };
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let questions = [[0u32, 2], [2, 4]];
        let options = [[4u32, 6], [6, 8], [0, 2], [2, 4]];
        let types = [0u8, 2];
        let option_question = [0u16, 0, 1, 1];
        let mut logits = [0u16; 4];
        // one fresh spec each time: its logits are a mutable borrow
        let check = |kind: Kind,
                     question_spans: &[[u32; 2]],
                     question_types: &[u8],
                     option_spans: &[[u32; 2]],
                     option_question: &[u16],
                     logits: &mut [u16],
                     context: u32| {
            Spec {
                kind,
                question_spans,
                question_types,
                option_spans,
                option_question,
                logits,
            }
            .validate(info, &prompt, context)
        };
        assert_eq!(
            check(Kind::JointSchema, &questions, &types, &options, &option_question, &mut logits, 0),
            Ok(())
        );
        // an empty prompt, or past the context
        assert_eq!(
            check(Kind::JointSchema, &questions, &types, &options, &option_question, &mut logits, 4),
            Err(ReadoutError::InvalidReadoutPrompt)
        );
        // a question type past the known ids
        let bad_types = [3u8, 0];
        assert_eq!(
            check(Kind::JointSchema, &questions, &bad_types, &options, &option_question, &mut logits, 0),
            Err(ReadoutError::UnknownReadoutType)
        );
        // a span past the prompt
        let bad_options = [[4u32, 6], [6, 8], [0, 2], [2, 9]];
        assert_eq!(
            check(Kind::JointSchema, &questions, &types, &bad_options, &option_question, &mut logits, 0),
            Err(ReadoutError::InvalidReadoutSpan)
        );
        // the option groups out of order
        let bad_oq = [1u16, 0, 0, 1];
        assert_eq!(
            check(Kind::JointSchema, &questions, &types, &options, &bad_oq, &mut logits, 0),
            Err(ReadoutError::InvalidReadoutGroups)
        );
        // a missing group
        let bad_oq = [0u16, 0, 0, 0];
        assert_eq!(
            check(Kind::JointSchema, &questions, &types, &options, &bad_oq, &mut logits, 0),
            Err(ReadoutError::InvalidReadoutGroups)
        );
        // a logit count mismatch
        let mut short = [0u16; 3];
        assert_eq!(
            check(Kind::JointSchema, &questions, &types, &options, &option_question, &mut short, 0),
            Err(ReadoutError::InvalidReadoutLogits)
        );
        // a kind the engine does not serve
        let none = Info { kinds: &[], ..info };
        let mut logits = [0u16; 4];
        let spec = Spec {
            kind: Kind::JointSchema,
            question_spans: &questions,
            question_types: &types,
            option_spans: &options,
            option_question: &option_question,
            logits: &mut logits,
        };
        assert_eq!(
            spec.validate(none, &prompt, 0),
            Err(ReadoutError::UnsupportedReadoutKind)
        );
    }

    #[test]
    fn the_admission_refuses_generation_and_requires_a_readout() {
        struct Eng {
            kinds: [Kind; 1],
        }
        impl Engine for Eng {
            fn readouts(&self) -> Option<Info<'_>> {
                Some(Info { kinds: &self.kinds, max_rows: 16, max_questions: 2, max_options: 4 })
            }
            fn context_window(&self) -> u32 {
                64
            }
            fn text_generation(&self) -> bool {
                false
            }
        }
        struct Req {
            max_tokens: u32,
        }
        impl Request<'static> for Req {
            fn readout(&self) -> Option<&'static Spec<'static>> { None }
            fn embedding(&self) -> bool { false }
            fn max_tokens(&self) -> u32 { self.max_tokens }
            fn drafts(&self) -> bool { false }
            fn sampling(&self) -> bool { false }
            fn structure(&self) -> bool { false }
            fn logprobs(&self) -> bool { false }
            fn prompt_logprobs(&self) -> bool { false }
            fn images(&self) -> usize { 0 }
            fn decode_spans(&self) -> usize { 0 }
            fn prompt(&self) -> &[u32] { &[1, 2] }
        }
        let eng = Eng { kinds: [Kind::JointSchema] };
        assert_eq!(admit(&eng, &Req { max_tokens: 0 }), Err(ReadoutError::NotAReadout));
    }
}
