//! Frame-level silence accounting shared by native speech backends.
//!
//! Port of `zig/src/core/speech_guard.zig` (276 lines).

/// The silence guard's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechError {
    BadSilenceSeconds,
    BadSilenceFloor,
    MissingSilenceFloor,
    BadSilenceMidSeconds,
    MissingSilenceMidVoiced,
    BadSilenceMidVoiced,
    BadSilenceOnset,
    BadSilenceOnsetVoiced,
}

impl std::fmt::Display for SpeechError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SpeechError::BadSilenceSeconds => "BadSilenceSeconds",
            SpeechError::BadSilenceFloor => "BadSilenceFloor",
            SpeechError::MissingSilenceFloor => "MissingSilenceFloor",
            SpeechError::BadSilenceMidSeconds => "BadSilenceMidSeconds",
            SpeechError::MissingSilenceMidVoiced => "MissingSilenceMidVoiced",
            SpeechError::BadSilenceMidVoiced => "BadSilenceMidVoiced",
            SpeechError::BadSilenceOnset => "BadSilenceOnset",
            SpeechError::BadSilenceOnsetVoiced => "BadSilenceOnsetVoiced",
        })
    }
}

impl std::error::Error for SpeechError {}

/// The silence guard's settings (upstream speech_guard.zig:4 Config).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Config {
    pub floor_dbfs: Option<f64>,
    pub seconds: Option<f64>,
    pub onset_seconds: Option<f64>,
    pub onset_voiced_seconds: Option<f64>,
    pub mid_seconds: Option<f64>,
    pub mid_min_voiced_s: Option<f64>,
}

impl Config {
    /// Check the thresholds are explicit, finite and ordered (upstream
    /// speech_guard.zig:12 validate).
    pub fn validate(&self) -> Result<(), SpeechError> {
        if let Some(seconds) = self.seconds {
            if !seconds.is_finite() || seconds < 0.0 {
                return Err(SpeechError::BadSilenceSeconds);
            }
        }
        if let Some(floor) = self.floor_dbfs {
            if !floor.is_finite() || floor > 0.0 || 10f64.powf(floor / 10.0) == 0.0 {
                return Err(SpeechError::BadSilenceFloor);
            }
        } else if self.seconds.unwrap_or(0.0) > 0.0 {
            return Err(SpeechError::MissingSilenceFloor);
        }
        if let Some(mid) = self.mid_seconds {
            if !(mid > 0.0 && mid < self.seconds.unwrap_or(0.0)) {
                return Err(SpeechError::BadSilenceMidSeconds);
            }
        }
        if self.mid_seconds.is_some() != self.mid_min_voiced_s.is_some() {
            return Err(SpeechError::MissingSilenceMidVoiced);
        }
        if let Some(s) = self.mid_min_voiced_s {
            if !s.is_finite() || s <= 0.0 {
                return Err(SpeechError::BadSilenceMidVoiced);
            }
        }
        if self.onset_seconds.is_none() && self.onset_voiced_seconds.is_none() {
            return Ok(());
        }
        let Some(onset) = self.onset_seconds else {
            return Err(SpeechError::BadSilenceOnset);
        };
        let Some(voiced) = self.onset_voiced_seconds else {
            return Err(SpeechError::BadSilenceOnsetVoiced);
        };
        if !(onset > 0.0 && onset < self.seconds.unwrap_or(0.0)) {
            return Err(SpeechError::BadSilenceOnset);
        }
        if !(voiced > 0.0 && voiced.is_finite()) {
            return Err(SpeechError::BadSilenceOnsetVoiced);
        }
        Ok(())
    }

    /// Whether the guard runs (a positive tail and a floor).
    pub fn enabled(&self) -> bool {
        self.seconds.unwrap_or(0.0) > 0.0 && self.floor_dbfs.is_some()
    }

    /// The refusal when the flags ride a non-speech model (upstream
    /// speech_guard.zig:34 refusal).
    pub fn refusal(&self, model_type: &str) -> Option<&'static str> {
        if model_type != "fish_omni"
            && (self.floor_dbfs.is_some()
                || self.seconds.is_some()
                || self.onset_seconds.is_some()
                || self.onset_voiced_seconds.is_some()
                || self.mid_seconds.is_some()
                || self.mid_min_voiced_s.is_some())
        {
            return Some("--silence-floor-dbfs, --silence-seconds, --silence-onset-s, --silence-onset-voiced-s and the silence-mid flags are for Drama speech: serve without them");
        }
        None
    }

    /// The startup sentence's rules for an enabled guard (upstream
    /// speech_guard.zig:42 format).
    pub fn rules(&self) -> String {
        let mut out = format!(
            "a reply ends after {} s below {} dBFS",
            self.seconds.expect("enabled"),
            self.floor_dbfs.expect("enabled")
        );
        if let Some(onset) = self.onset_seconds {
            out.push_str(&format!(
                ", or after {onset} s below it with under {} s voiced",
                self.onset_voiced_seconds.expect("validated")
            ));
        }
        if let Some(mid) = self.mid_seconds {
            out.push_str(&format!(
                ", or as silence when it stops after {mid} s below it with at least {} s voiced",
                self.mid_min_voiced_s.expect("validated")
            ));
        }
        out
    }
}

impl std::fmt::Display for Config {
    /// The startup sentence's rules, like upstream's `Config.format`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.rules())
    }
}

/// The running guard (upstream speech_guard.zig:49 Guard).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Guard {
    pub floor_power: f64,
    pub limit: f64,
    /// Silent samples that end a synthesis voiced for fewer than
    /// `onset_voiced` samples.
    pub onset_limit: f64,
    pub onset_voiced: f64,
    pub mid: f64,
    pub mid_min_voiced: f64,
    pub silent_samples: usize,
    pub voiced_samples: usize,
    pub tripped: bool,
    pub mid_tripped: bool,
}

impl Guard {
    /// A guard for the config at a sample rate (a disabled one has a zero
    /// limit).
    pub fn init(c: Config, sample_rate: u32) -> Guard {
        if !c.enabled() {
            return Guard::default();
        }
        let rate = sample_rate as f64;
        Guard {
            floor_power: 10f64.powf(c.floor_dbfs.expect("enabled") / 10.0),
            limit: c.seconds.expect("enabled") * rate,
            onset_limit: c.onset_seconds.unwrap_or(0.0) * rate,
            onset_voiced: c.onset_voiced_seconds.unwrap_or(0.0) * rate,
            mid: c.mid_seconds.unwrap_or(0.0) * rate,
            mid_min_voiced: c.mid_min_voiced_s.unwrap_or(0.0) * rate,
            ..Guard::default()
        }
    }

    /// Account the PCM frames, returning the sample index the reply ends at
    /// (the whole slice when the guard is off, 0 after a trip)
    /// (upstream speech_guard.zig:76 hear).
    pub fn hear(&mut self, pcm: &[f32], frame_length: usize) -> usize {
        if self.limit == 0.0 {
            return pcm.len();
        }
        if self.tripped {
            return 0;
        }
        assert!(
            frame_length > 0 && pcm.len() % frame_length == 0,
            "whole frames"
        );
        let mut end: usize = 0;
        while end < pcm.len() {
            let mut power: f64 = 0.0;
            for sample in &pcm[end..][..frame_length] {
                let x: f64 = *sample as f64;
                power += x * x;
            }
            end += frame_length;
            if power < self.floor_power * frame_length as f64 {
                self.silent_samples += frame_length;
            } else {
                self.silent_samples = 0;
                self.voiced_samples += frame_length;
            }
            let silent = self.silent_samples as f64;
            if silent >= self.limit
                || (silent >= self.onset_limit && (self.voiced_samples as f64) < self.onset_voiced)
            {
                self.tripped = true;
                return end;
            }
        }
        end
    }

    /// At end of speech: the mid rule needs both its silent run and the
    /// configured prior voiced audio (upstream speech_guard.zig:104
    /// endSpeech).
    pub fn end_speech(&mut self) {
        if self.mid == 0.0 || self.tripped || (self.silent_samples as f64) < self.mid {
            return;
        }
        if (self.voiced_samples as f64) < self.mid_min_voiced {
            return;
        }
        self.tripped = true;
        self.mid_tripped = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_tail_cuts_at_a_frame_boundary_and_latches_before_later_speech() {
        // upstream speech_guard.zig:112's test
        let mut guard = Guard::init(
            Config {
                floor_dbfs: Some(-20.0),
                seconds: Some(0.5),
                ..Config::default()
            },
            8,
        );
        let pcm = [0.25f32, -0.25, 0.0, 0.0, 0.0, 0.0, 0.25, -0.25];
        assert_eq!(guard.hear(&pcm, 2), 6);
        assert!(guard.tripped);
        assert_eq!(guard.voiced_samples, 2);
        assert_eq!(guard.hear(&pcm, 2), 0);
    }

    #[test]
    fn quiet_voiced_frames_reset_silence_and_disabled_guard_preserves_all_samples() {
        // upstream speech_guard.zig:121's test
        let mut guard = Guard::init(
            Config {
                floor_dbfs: Some(-80.0),
                seconds: Some(0.5),
                ..Config::default()
            },
            8,
        );
        let pcm = [0.0f32, 0.0, 0.001, -0.001, 0.0, 0.0, 0.001, -0.001];
        assert_eq!(guard.hear(&pcm, 2), pcm.len());
        assert!(!guard.tripped);
        let mut off = Guard::init(Config::default(), 8);
        let silent = [0f32; 16];
        assert_eq!(off.hear(&silent, 2), silent.len());
        assert!(!off.tripped);
    }

    #[test]
    fn silence_configuration_requires_explicit_finite_thresholds() {
        // upstream speech_guard.zig:132's test
        Config::default().validate().unwrap();
        let err = |c: Config| c.validate().err();
        assert_eq!(err(Config { seconds: Some(1.0), ..Config::default() }), Some(SpeechError::MissingSilenceFloor));
        for c in [
            Config { floor_dbfs: Some(-20.0), mid_seconds: Some(0.5), ..Config::default() },
            Config { floor_dbfs: Some(-20.0), seconds: Some(1.0), mid_seconds: Some(0.0), ..Config::default() },
            Config { floor_dbfs: Some(-20.0), seconds: Some(1.0), mid_seconds: Some(1.0), ..Config::default() },
            Config { floor_dbfs: Some(-20.0), seconds: Some(1.0), mid_seconds: Some(f64::NAN), ..Config::default() },
        ] {
            assert_eq!(err(c), Some(SpeechError::BadSilenceMidSeconds));
        }
        assert_eq!(err(Config { seconds: Some(f64::INFINITY), ..Config::default() }), Some(SpeechError::BadSilenceSeconds));
        assert_eq!(err(Config { floor_dbfs: Some(1.0), ..Config::default() }), Some(SpeechError::BadSilenceFloor));
        Config { floor_dbfs: Some(-50.0), seconds: Some(2.0), onset_seconds: Some(1.0), onset_voiced_seconds: Some(0.5), ..Config::default() }.validate().unwrap();
        for c in [
            Config { floor_dbfs: Some(-50.0), seconds: Some(2.0), onset_seconds: Some(2.0), onset_voiced_seconds: Some(0.5), ..Config::default() },
            Config { onset_seconds: Some(1.0), onset_voiced_seconds: Some(0.5), ..Config::default() },
            Config { floor_dbfs: Some(-50.0), seconds: Some(2.0), onset_voiced_seconds: Some(0.5), ..Config::default() },
            Config { floor_dbfs: Some(-50.0), seconds: Some(2.0), onset_seconds: Some(0.0), onset_voiced_seconds: Some(0.5), ..Config::default() },
            Config { onset_seconds: Some(0.0), onset_voiced_seconds: Some(0.0), ..Config::default() },
        ] {
            assert_eq!(err(c), Some(SpeechError::BadSilenceOnset));
        }
        for c in [
            Config { floor_dbfs: Some(-50.0), seconds: Some(2.0), onset_seconds: Some(1.0), ..Config::default() },
            Config { floor_dbfs: Some(-50.0), seconds: Some(2.0), onset_seconds: Some(1.0), onset_voiced_seconds: Some(0.0), ..Config::default() },
        ] {
            assert_eq!(err(c), Some(SpeechError::BadSilenceOnsetVoiced));
        }
    }

    #[test]
    fn end_of_speech_in_a_mid_silence_trips_after_shorter_pauses_or_with_the_rule_off_it_does_not() {
        // upstream speech_guard.zig:153's test
        let hole = [0.25f32, -0.25, 0.0, 0.0, 0.0, 0.0];
        let pauses = [0.25f32, -0.25, 0.0, 0.0, 0.25, -0.25, 0.0, 0.0];
        let mid = Config { floor_dbfs: Some(-20.0), seconds: Some(1.0), mid_seconds: Some(0.5), mid_min_voiced_s: Some(0.25), ..Config::default() };
        let mut guard = Guard::init(mid, 8);
        assert_eq!(guard.hear(&hole, 2), hole.len());
        assert!(!guard.tripped);
        guard.end_speech();
        assert!(guard.tripped && guard.mid_tripped);
        let mut paused = Guard::init(mid, 8);
        assert_eq!(paused.hear(&pauses, 2), pauses.len());
        paused.end_speech();
        assert!(!paused.tripped);
        let mut off = Guard::init(Config { floor_dbfs: Some(-20.0), seconds: Some(1.0), ..Config::default() }, 8);
        assert_eq!(off.hear(&hole, 2), hole.len());
        off.end_speech();
        assert!(!off.tripped);
    }

    #[test]
    fn a_tail_trip_before_end_of_speech_is_not_a_mid_trip() {
        // upstream speech_guard.zig:171's test
        let mut guard = Guard::init(
            Config { floor_dbfs: Some(-20.0), seconds: Some(0.75), mid_seconds: Some(0.5), mid_min_voiced_s: Some(0.25), ..Config::default() },
            8,
        );
        let pcm = [0.25f32, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(guard.hear(&pcm, 2), 8);
        guard.end_speech();
        assert!(guard.tripped && !guard.mid_tripped);
    }

    #[test]
    fn silence_flags_are_refused_on_text_even_when_explicitly_disabled() {
        // upstream speech_guard.zig:179's test
        for config in [
            Config { floor_dbfs: Some(-80.0), ..Config::default() },
            Config { seconds: Some(0.0), ..Config::default() },
            Config { seconds: Some(1.0), ..Config::default() },
            Config { onset_seconds: Some(0.0), ..Config::default() },
            Config { onset_voiced_seconds: Some(0.0), ..Config::default() },
            Config { mid_seconds: Some(0.0), ..Config::default() },
            Config { mid_seconds: Some(1.0), ..Config::default() },
        ] {
            assert!(config.refusal("nemotron_h").is_some());
            assert!(config.refusal("fish_omni").is_none());
        }
        assert!(Config::default().refusal("nemotron_h").is_none());
    }

    #[test]
    fn the_startup_sentence_adds_the_onset_rule_only_when_it_is_set() {
        // upstream speech_guard.zig:187's test
        let tail = Config { floor_dbfs: Some(-60.0), seconds: Some(8.0), ..Config::default() };
        let off = "a reply ends after 8 s below -60 dBFS";
        assert_eq!(tail.rules(), off);
        let onset = Config { onset_seconds: Some(2.0), onset_voiced_seconds: Some(0.25), ..tail };
        assert_eq!(onset.rules(), format!("{off}, or after 2 s below it with under 0.25 s voiced"));
    }

    #[test]
    fn the_startup_sentence_adds_the_mid_rule_only_when_it_is_set() {
        // upstream speech_guard.zig:199's test
        let tail = Config { floor_dbfs: Some(-60.0), seconds: Some(8.0), ..Config::default() };
        let off = "a reply ends after 8 s below -60 dBFS";
        assert_eq!(tail.rules(), off);
        let mid = Config { mid_seconds: Some(6.0), mid_min_voiced_s: Some(2.0), ..tail };
        assert_eq!(mid.rules(), format!("{off}, or as silence when it stops after 6 s below it with at least 2 s voiced"));
    }

    #[test]
    fn mid_silence_needs_the_explicit_voiced_minimum_inclusive_and_cumulative_across_phrases() {
        // upstream speech_guard.zig:211's test
        let voiced = [0.25f32, -0.25];
        let silence = [0f32, 0.0, 0.0, 0.0];
        for frames in 0..6 {
            let mut g = Guard::init(
                Config { floor_dbfs: Some(-20.0), seconds: Some(1.0), mid_seconds: Some(0.5), mid_min_voiced_s: Some(1.0), ..Config::default() },
                8,
            );
            for _ in 0..frames {
                g.hear(&voiced, 2);
                g.hear(&silence[..2], 2);
            }
            g.hear(&silence, 2);
            g.end_speech();
            assert_eq!(frames >= 4, g.mid_tripped, "{frames}");
        }
    }

    #[test]
    fn mid_voiced_calibration_has_no_default_and_must_be_positive_and_finite() {
        // upstream speech_guard.zig:226's test
        let mut c = Config { floor_dbfs: Some(-20.0), seconds: Some(1.0), mid_seconds: Some(0.5), ..Config::default() };
        assert_eq!(c.validate().err(), Some(SpeechError::MissingSilenceMidVoiced));
        for bad in [0.0f64, -1.0, f64::INFINITY, f64::NAN] {
            c.mid_min_voiced_s = Some(bad);
            assert_eq!(c.validate().err(), Some(SpeechError::BadSilenceMidVoiced), "{bad}");
        }
        c.mid_min_voiced_s = Some(1.0);
        c.validate().unwrap();
        c.mid_seconds = None;
        assert_eq!(c.validate().err(), Some(SpeechError::MissingSilenceMidVoiced));
    }

    #[test]
    fn onset_and_mid_rules_together_the_onset_cut_keeps_its_frame_and_the_mid_relabel_is_unchanged() {
        // upstream speech_guard.zig:239's test
        let both = Config {
            floor_dbfs: Some(-20.0),
            seconds: Some(1.0),
            onset_seconds: Some(0.5),
            onset_voiced_seconds: Some(0.5),
            mid_seconds: Some(0.5),
            mid_min_voiced_s: Some(0.25),
        };
        both.validate().unwrap();
        assert_eq!(
            Config { mid_seconds: Some(1.0), ..both }.validate().err(),
            Some(SpeechError::BadSilenceMidSeconds)
        );
        assert_eq!(
            Config { onset_seconds: Some(1.0), ..both }.validate().err(),
            Some(SpeechError::BadSilenceOnset)
        );
        let onset = Config { mid_seconds: None, mid_min_voiced_s: None, ..both };
        let mid = Config { onset_seconds: None, onset_voiced_seconds: None, ..both };
        // one voiced frame, then the onset run: cut after sample 6, never a mid trip
        let early = [0.25f32, -0.25, 0.0, 0.0, 0.0, 0.0, 0.25, -0.25];
        // two voiced frames clear the onset minimum; speech then ends in a mid run
        let late = [0.25f32, -0.25, 0.25, -0.25, 0.0, 0.0, 0.0, 0.0];
        for (pcm, alone, kept, mid_trip) in [
            (&early[..], onset, 6usize, false),
            (&late[..], mid, late.len(), true),
        ] {
            let mut together = Guard::init(both, 8);
            let mut single = Guard::init(alone, 8);
            assert_eq!(together.hear(pcm, 2), kept);
            assert_eq!(single.hear(pcm, 2), kept);
            together.end_speech();
            single.end_speech();
            assert!(together.tripped && single.tripped);
            assert_eq!(mid_trip, together.mid_tripped);
            assert_eq!(mid_trip, single.mid_tripped);
        }
        let rules = "a reply ends after 1 s below -20 dBFS, or after 0.5 s below it with under 0.5 s voiced, or as silence when it stops after 0.5 s below it with at least 0.25 s voiced";
        assert_eq!(both.rules(), rules);
        assert_eq!(both.to_string(), rules); // port-added: Display matches upstream `{f}`
        assert!(both.refusal("nemotron_h").is_some() && both.refusal("fish_omni").is_none());
    }
}
