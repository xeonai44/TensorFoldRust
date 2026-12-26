//! Physical weights and independent state slots in execution order.
//!
//! Port of `zig/src/families/qwen3_5/loop_schedule.zig` (115 lines).

use crate::loop_config;

/// The schedule's fixed capacity.
pub const MAX_STEPS: usize = 512;

/// One execution in the schedule.
///
/// Upstream: `loop_schedule.zig:5  pub const Step`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Step {
    pub layer: usize,
    pub delta: Option<usize>,
    pub attention: Option<usize>,
    pub inside: bool,
    pub enter: bool,
    pub leave: bool,
}

/// The schedule's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ScheduleTooLarge,
    BadLoopConfig,
    LoopTapRepeated,
    BadTap,
    LoopTapInsideMhc,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ScheduleTooLarge => "ScheduleTooLarge",
            Error::BadLoopConfig => "BadLoopConfig",
            Error::LoopTapRepeated => "LoopTapRepeated",
            Error::BadTap => "BadTap",
            Error::LoopTapInsideMhc => "LoopTapInsideMhc",
        })
    }
}

impl std::error::Error for Error {}

/// A tap needs a single execution that leaves a materialized hidden row.
///
/// Upstream: `loop_schedule.zig:19  pub fn validateTap`.
///
/// # Errors
/// [`Error::LoopTapRepeated`], [`Error::BadTap`] or
/// [`Error::LoopTapInsideMhc`].
pub fn validate_tap(steps: &[Step], layer: usize) -> Result<(), Error> {
    let mut found: Option<Step> = None;
    for &s in steps {
        if s.layer != layer {
            continue;
        }
        if found.is_some() {
            return Err(Error::LoopTapRepeated);
        }
        found = Some(s);
    }
    let step = found.ok_or(Error::BadTap)?;
    if step.inside && !step.leave {
        return Err(Error::LoopTapInsideMhc);
    }
    Ok(())
}

/// The built schedule.
///
/// Upstream: `loop_schedule.zig:30  pub const Schedule`.
#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    steps: [Step; MAX_STEPS],
    len: usize,
    pub deltas: usize,
    pub attentions: usize,
}

impl Default for Schedule {
    fn default() -> Self {
        Schedule {
            steps: [Step::default(); MAX_STEPS],
            len: 0,
            deltas: 0,
            attentions: 0,
        }
    }
}

impl Schedule {
    /// The schedule's steps.
    ///
    /// Upstream: `loop_schedule.zig:36  pub fn slice`.
    #[must_use]
    pub fn slice(&self) -> &[Step] {
        &self.steps[..self.len]
    }

    fn add(
        &mut self,
        linear: &[bool],
        layer: usize,
        mhc: Option<loop_config::Mhc>,
    ) -> Result<(), Error> {
        if self.len == MAX_STEPS {
            return Err(Error::ScheduleTooLarge);
        }
        let mut step = Step {
            layer,
            ..Step::default()
        };
        if linear[layer] {
            step.delta = Some(self.deltas);
            self.deltas += 1;
        } else {
            step.attention = Some(self.attentions);
            self.attentions += 1;
        }
        if let Some(m) = mhc {
            step.inside = layer >= m.start && layer < m.end;
            step.enter = layer == m.start;
            step.leave = layer + 1 == m.end;
        }
        self.steps[self.len] = step;
        self.len += 1;
        Ok(())
    }
}

/// Build the execution order for `linear` and an optional loop config.
///
/// Upstream: `loop_schedule.zig:60  pub fn build`.
///
/// # Errors
/// [`Error::ScheduleTooLarge`] or [`Error::BadLoopConfig`].
pub fn build(linear: &[bool], lp: Option<loop_config::Config>) -> Result<Schedule, Error> {
    let mut s = Schedule::default();
    if let Some(c) = lp {
        if c.start >= c.end || c.end > linear.len() || c.count == 0 {
            return Err(Error::BadLoopConfig);
        }
        for i in 0..c.start {
            s.add(linear, i, c.mhc)?;
        }
        for _ in 0..c.count {
            for i in c.start..c.end {
                s.add(linear, i, c.mhc)?;
            }
        }
        for i in c.end..linear.len() {
            s.add(linear, i, c.mhc)?;
        }
    } else {
        for i in 0..linear.len() {
            s.add(linear, i, None)?;
        }
    }
    Ok(s)
}

/// The execution actions of one step.
///
/// Upstream: `loop_schedule.zig:75  pub const Decision`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    pub enter: bool,
    pub route: bool,
    pub first_add: bool,
    pub second_add: bool,
    pub merge: bool,
    pub leave: bool,
    pub pending: bool,
}

impl Decision {
    /// The ordered kernel actions.
    ///
    /// Upstream: `loop_schedule.zig:85  pub fn actions`.
    #[must_use]
    pub fn actions(self) -> Actions {
        let mut out = Actions::default();
        if self.enter {
            out.add(Action::Enter);
        }
        if self.route {
            out.add(Action::Route);
        }
        out.add(if self.first_add {
            Action::NormAdd
        } else {
            Action::NormPlain
        });
        out.add(Action::Mixer);
        if self.merge {
            out.add(Action::Merge);
        }
        if self.route {
            out.add(Action::Route);
        }
        out.add(if self.second_add {
            Action::NormAdd
        } else {
            Action::NormPlain
        });
        out.add(Action::Mlp);
        if self.merge {
            out.add(Action::Merge);
        }
        if self.leave {
            out.add(Action::Leave);
        }
        out
    }
}

/// One action of a step.
///
/// Upstream: `loop_schedule.zig:104  pub const Action`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Enter,
    Route,
    NormAdd,
    NormPlain,
    Mixer,
    Merge,
    Mlp,
    Leave,
}

/// A step's action list.
///
/// Upstream: `loop_schedule.zig:105  pub const Actions`.
#[derive(Clone, Copy, Debug)]
pub struct Actions {
    items: [Action; 10],
    len: usize,
}

impl Default for Actions {
    fn default() -> Self {
        Actions {
            items: [Action::Mlp; 10],
            len: 0,
        }
    }
}

impl Actions {
    fn add(&mut self, item: Action) {
        self.items[self.len] = item;
        self.len += 1;
    }

    /// The emitted actions.
    ///
    /// Upstream: `loop_schedule.zig:114  pub fn slice`.
    #[must_use]
    pub fn slice(&self) -> &[Action] {
        &self.items[..self.len]
    }
}

/// Decide one step's actions given whether a previous add is pending.
///
/// Upstream: `loop_schedule.zig:119  pub fn decide`.
#[must_use]
pub fn decide(step: Step, pending: bool) -> Decision {
    Decision {
        enter: step.enter,
        route: step.inside,
        first_add: !step.inside && pending,
        second_add: !step.inside,
        merge: step.inside,
        leave: step.leave,
        pending: !step.inside,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const JSON: &str = concat!(
        "{\"loop_settings\":{\"start\":4,\"end\":28,\"eval_count\":2,\"counts\":[2]},",
        " \"mhc\":{\"start\":4,\"end\":28,\"streams\":2,\"iterations\":20,\"fixed_identity\":false,\"pre_scale\":1.0}}"
    );

    fn config_of(text: &str) -> loop_config::Config {
        let doc: Value = serde_json::from_str(text).expect("json");
        loop_config::parse(doc.as_object().expect("object"), 32).expect("config")
    }

    /// Mirrors `loop_schedule_test.zig:9  test "loop config and execution schedule"`.
    #[test]
    fn loop_config_and_execution_schedule() {
        let c = config_of(JSON);
        let mut linear = [true; 32];
        for (i, v) in linear.iter_mut().enumerate() {
            if i % 4 == 3 {
                *v = false;
            }
        }
        let s = build(&linear, Some(c)).expect("schedule");
        assert_eq!(56, s.len);
        assert_eq!(42, s.deltas);
        assert_eq!(14, s.attentions);
        let mut di = 0usize;
        let mut ai = 0usize;
        for (i, step) in s.slice().iter().enumerate() {
            let layer = if i < 4 {
                i
            } else if i < 52 {
                4 + (i - 4) % 24
            } else {
                i - 24
            };
            assert_eq!(layer, step.layer);
            assert_eq!((4..28).contains(&layer), step.inside);
            assert_eq!(layer == 4, step.enter);
            assert_eq!(layer == 27, step.leave);
            if linear[layer] {
                assert_eq!(Some(di), step.delta);
                assert_eq!(None, step.attention);
                di += 1;
            } else {
                assert_eq!(Some(ai), step.attention);
                assert_eq!(None, step.delta);
                ai += 1;
            }
        }
        let identity = build(&linear, None).expect("identity");
        assert_eq!(32, identity.slice().len());
        for (i, step) in identity.slice().iter().enumerate() {
            assert_eq!(i, step.layer);
        }
        assert_eq!(24, identity.deltas);
        assert_eq!(8, identity.attentions);
        assert!(c.with_loops(0).is_err());
        assert!(c.with_loops(5).is_err());
        assert_eq!(4, c.with_loops(4).expect("four").count);
    }

    /// Mirrors `loop_schedule_test.zig:52  test "loop config rejects malformed values"`.
    #[test]
    fn loop_config_rejects_malformed_values() {
        for input in [
            r#"{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[1]}}"#,
            r#"{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[2]},"mhc":{"start":3,"end":5,"streams":2,"iterations":20,"fixed_identity":false}}"#,
            r#"{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[2]},"mhc":{"start":4,"end":28,"streams":3,"iterations":20,"fixed_identity":false}}"#,
            r#"{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[2],"use_gate":true}}"#,
            r#"{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[2],"use_gate":null}}"#,
            r#"{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[2]},"mhc":{"start":4,"end":28,"streams":2,"iterations":20,"fixed_identity":false,"unknown":0}}"#,
        ] {
            let doc: Value = serde_json::from_str(input).expect("json");
            assert_eq!(
                loop_config::parse(doc.as_object().expect("object"), 32),
                Err(loop_config::BadLoopConfig)
            );
        }
    }

    /// Mirrors `loop_schedule_test.zig:65  test "loop config accepts use_gate false, ignores other loop keys and allows 4 streams"`.
    #[test]
    fn loop_config_accepts_use_gate_false_ignores_other_loop_keys_and_allows_4_streams() {
        for input in [
            r#"{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[2],"use_gate":false}}"#,
            r#"{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[2],"unknown":0,"note":{"a":1}}}"#,
            r#"{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[2]},"mhc":{"start":4,"end":28,"streams":4,"iterations":20,"fixed_identity":false}}"#,
        ] {
            let doc: Value = serde_json::from_str(input).expect("json");
            loop_config::parse(doc.as_object().expect("object"), 32).expect("accepted");
        }
    }

    /// Mirrors `loop_schedule_test.zig:75  test "loop config keeps any iteration count and pre_scale"`.
    #[test]
    fn loop_config_keeps_any_iteration_count_and_pre_scale() {
        let doc: Value = serde_json::from_str(concat!(
            r#"{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[2]},"#,
            r#""mhc":{"start":4,"end":28,"streams":2,"iterations":7,"fixed_identity":false,"pre_scale":1.75}}"#
        ))
        .expect("json");
        let m = loop_config::parse(doc.as_object().expect("object"), 32)
            .expect("config")
            .mhc
            .expect("mhc");
        assert_eq!(7, m.iterations);
        assert_eq!(1.75, m.pre_scale);
    }

    /// Mirrors `loop_schedule_test.zig:84  test "mHC decisions follow every checkpoint step and plain identity"`.
    #[test]
    fn mhc_decisions_follow_every_checkpoint_step_and_plain_identity() {
        let c = config_of(JSON);
        let mut linear = [true; 32];
        for (i, v) in linear.iter_mut().enumerate() {
            if i % 4 == 3 {
                *v = false;
            }
        }
        let s = build(&linear, Some(c)).expect("schedule");
        let mut pending = false;
        for &st in s.slice() {
            let d = decide(st, pending);
            assert_eq!(st.enter, d.enter);
            assert_eq!(st.inside, d.route);
            assert_eq!(if st.inside { false } else { pending }, d.first_add);
            assert_eq!(!st.inside, d.second_add);
            assert_eq!(st.inside, d.merge);
            assert_eq!(st.leave, d.leave);
            let got = d.actions();
            let mut expected: Vec<Action> = Vec::new();
            if st.enter {
                expected.push(Action::Enter);
            }
            if st.inside {
                expected.extend([
                    Action::Route,
                    Action::NormPlain,
                    Action::Mixer,
                    Action::Merge,
                    Action::Route,
                    Action::NormPlain,
                    Action::Mlp,
                    Action::Merge,
                ]);
            } else {
                expected.extend([
                    if pending { Action::NormAdd } else { Action::NormPlain },
                    Action::Mixer,
                    Action::NormAdd,
                    Action::Mlp,
                ]);
            }
            if st.leave {
                expected.push(Action::Leave);
            }
            assert_eq!(expected.as_slice(), got.slice());
            pending = d.pending;
            assert_eq!(!st.inside, pending);
        }
        let plain = build(&linear, None).expect("plain");
        pending = false;
        for (i, &st) in plain.slice().iter().enumerate() {
            let d = decide(st, pending);
            assert_eq!(i != 0, d.first_add);
            assert!(d.second_add && !d.route && !d.enter && !d.leave && !d.merge);
            let got = d.actions();
            let expected = [
                if i == 0 { Action::NormPlain } else { Action::NormAdd },
                Action::Mixer,
                Action::NormAdd,
                Action::Mlp,
            ];
            assert_eq!(&expected, got.slice());
            pending = d.pending;
        }
    }
}
