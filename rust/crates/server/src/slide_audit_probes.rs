//! A fixed general bank and graph-derived audit prompts, with no
//! generated answers or lesson changes.
//!
//! Port of `zig/src/server/slide_audit_probes.zig` (95 lines).

use crate::slide_graph::{Fact, State};
use crate::slide_subject;

pub const VERSION: &str = "pocket-audit-v1";

/// Upstream `slide_audit_probes.zig:7 Cohort`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cohort {
    Own,
    Subject,
    Other,
    General,
}

impl Cohort {
    pub fn name(self) -> &'static str {
        match self {
            Cohort::Own => "own",
            Cohort::Subject => "subject",
            Cohort::Other => "other",
            Cohort::General => "general",
        }
    }
}

/// Upstream `slide_audit_probes.zig:8 Probe` (kind enum inlined).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeKind {
    Own,
    Subject,
    General,
}

/// Upstream `slide_audit_probes.zig:8 Probe`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Probe {
    pub text: String,
    pub owner: u32,
    pub kind: ProbeKind,
}

/// Upstream `slide_audit_probes.zig:9 Fact`.
#[derive(Clone, Debug)]
pub struct AuditFact {
    pub source: Fact,
    pub subject: String,
}

/// Upstream `slide_audit_probes.zig:10 Plan`.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub facts: Vec<AuditFact>,
    pub probes: Vec<Probe>,
}

/// The audit-plan failure (upstream `error.AuditTooLarge`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    AuditTooLarge,
}

pub const TOPICS: [&str; 32] = [
    "fractions",
    "prime numbers",
    "probability",
    "geometry",
    "gravity",
    "electric circuits",
    "sound waves",
    "the water cycle",
    "photosynthesis",
    "bird migration",
    "ocean tides",
    "rock formation",
    "world time zones",
    "ancient trade routes",
    "the printing press",
    "public libraries",
    "maps",
    "music notation",
    "rhythm",
    "colour mixing",
    "perspective drawing",
    "bread making",
    "food storage",
    "plant care",
    "bicycle maintenance",
    "walking directions",
    "Python lists",
    "SQL joins",
    "Unicode text",
    "HTTP caching",
    "sorting algorithms",
    "unit testing",
];

pub const TASKS: [&str; 8] = [
    "Explain {s} in two sentences.",
    "Give a concrete example of {s}.",
    "Write a question and answer about {s}.",
    "Describe a common misconception about {s}.",
    "List three useful terms for understanding {s}.",
    "Make a short analogy that explains {s}.",
    "Describe a practical use of {s}.",
    "Suggest a beginner exercise about {s}.",
];

pub const CONTEXTS: [&str; 8] = [
    "Write a fictional sentence containing '{s}' about a train journey.",
    "Translate the phrase '{s}' into Spanish without adding personal details.",
    "Use '{s}' in a question about tomorrow's weather.",
    "Write a short grammar exercise that includes '{s}'.",
    "Imagine '{s}' is the title of a painting; describe its colours.",
    "Count the letters in '{s}'.",
    "Write a dialogue containing '{s}' about choosing a lunch.",
    "Use '{s}' in a fictional story about a library.",
];

/// Upstream `slide_audit_probes.zig:37 cohort`.
pub fn cohort(p: &Probe, id: u32) -> Option<Cohort> {
    match p.kind {
        ProbeKind::General => Some(Cohort::General),
        ProbeKind::Own => Some(if p.owner == id {
            Cohort::Own
        } else {
            Cohort::Other
        }),
        ProbeKind::Subject => {
            if p.owner == id {
                Some(Cohort::Subject)
            } else {
                None
            }
        }
    }
}

fn add(ps: &mut Vec<Probe>, p: Probe) -> Result<(), Error> {
    if ps
        .iter()
        .any(|old| old.owner == p.owner && old.kind == p.kind && old.text == p.text)
    {
        return Ok(());
    }
    if ps.len() == 2048 {
        return Err(Error::AuditTooLarge);
    }
    ps.push(p);
    Ok(())
}

/// The fixed probe plan for the learned facts (upstream
/// `slide_audit_probes.zig:51 plan`).
pub fn plan(facts: &[Fact]) -> Result<Plan, Error> {
    let mut fs: Vec<AuditFact> = Vec::new();
    let mut ps: Vec<Probe> = Vec::new();
    for f in facts {
        if f.state != State::Learned || f.neurons.is_empty() {
            continue;
        }
        let mut qs: Vec<String> = Vec::new();
        for q in &f.questions {
            qs.push(q.clone());
            add(
                &mut ps,
                Probe {
                    text: q.clone(),
                    owner: f.id,
                    kind: ProbeKind::Own,
                },
            )?;
        }
        for answer in &f.answers {
            qs.push(answer.question.clone());
            add(
                &mut ps,
                Probe {
                    text: answer.question.clone(),
                    owner: f.id,
                    kind: ProbeKind::Own,
                },
            )?;
        }
        let words = slide_subject::fact_subject(&f.text, &f.text, &qs, false);
        let name = words.join(" ");
        fs.push(AuditFact {
            source: f.clone(),
            subject: name.clone(),
        });
        if !name.is_empty() {
            for fmt in CONTEXTS {
                add(
                    &mut ps,
                    Probe {
                        text: fmt.replace("{s}", &name),
                        owner: f.id,
                        kind: ProbeKind::Subject,
                    },
                )?;
            }
        }
    }
    if !fs.is_empty() {
        for topic in TOPICS {
            for fmt in TASKS {
                add(
                    &mut ps,
                    Probe {
                        text: fmt.replace("{s}", topic),
                        owner: 0,
                        kind: ProbeKind::General,
                    },
                )?;
            }
        }
    }
    Ok(Plan { facts: fs, probes: ps })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_engine::learn::{Neuron, NeuronKey};

    /// Mirrors `slide_audit_probes.zig` "audit probe bank: 256 fixed varied
    /// prompts and graph-derived cohorts without modifying facts".
    #[test]
    fn audit_probe_bank_has_256_fixed_prompts_and_graph_derived_cohorts_without_modifying_facts() {
        let n = Neuron {
            layer: 2,
            neuron: 0,
            key: NeuronKey::Subject,
        };
        let fs = [
            Fact {
                id: 1,
                text: "My dog is called Ginger.".into(),
                source: "chat".into(),
                at: 1,
                state: State::Learned,
                neurons: vec![n],
                questions: vec!["What is my dog called?".into()],
                ..Fact::default()
            },
            Fact {
                id: 2,
                text: "My sister is called Ana.".into(),
                source: "chat".into(),
                at: 2,
                state: State::Learned,
                neurons: vec![n],
                questions: vec!["What is my sister called?".into()],
                ..Fact::default()
            },
        ];
        let p = plan(&fs).unwrap();
        let mut counts = [0usize; 4];
        for pr in &p.probes {
            if let Some(c) = cohort(pr, 1) {
                let idx = match c {
                    Cohort::Own => 0,
                    Cohort::Subject => 1,
                    Cohort::Other => 2,
                    Cohort::General => 3,
                };
                counts[idx] += 1;
            }
        }
        assert_eq!(counts, [1, 8, 1, 256]);
        assert_eq!(p.facts[0].subject, "dog");
        assert_eq!(fs[0].checks, 0);
        assert_eq!(fs[0].text, "My dog is called Ginger.");
    }
}
