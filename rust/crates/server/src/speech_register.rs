//! The register guard: whether a phrase after the first opens far above the
//! reply's other phrases in pitch.
//!
//! Port of `zig/src/server/speech_register.zig` (157 lines).

/// Uses Praat's published To Pitch (ac) parameter defaults, not its
/// analysis; measured values can differ.
const FLOOR_HZ: f32 = 75.0;
const CEILING_HZ: f32 = 600.0;
const VOICING: f32 = 0.45;
const SILENCE: f32 = 0.03;
const OCTAVE_COST: f32 = 0.01;
/// Pitch is read every 10 ms over windows of two frames, the audio averaged
/// down to 8 to 16 kHz.
const FRAMES_PER_S: usize = 100;
const MIN_RATE: u32 = 8000;
/// Unvoiced runs of 0.25 s part phrases; an opening is the median pitch of a
/// phrase's first 0.25 s voiced.
const REST_FRAMES: usize = 25;
const OPEN_FRAMES: usize = 25;

/// A window's sample count, and the correlation lags' array length.
const X_LEN: usize = 4 * MIN_RATE as usize / FRAMES_PER_S + 2 * MIN_RATE as usize / 75 + 2;
const R_LEN: usize = 2 * MIN_RATE as usize / 75 + 2;

/// A phrase after the first trips at `st` semitones over the others' median
/// opening with `high`% of it over `high_hz`.
///
/// Upstream: `speech_register.zig:19  pub const Rule`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rule {
    pub st: Option<f64>,
    pub high: Option<f64>,
    pub high_hz: Option<f64>,
}

/// A rule that cannot be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleError {
    /// Some thresholds are set but not all.
    MissingThreshold,
    /// A threshold is out of range.
    BadThreshold,
}

impl std::fmt::Display for RuleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RuleError::MissingThreshold => "missing register threshold",
            RuleError::BadThreshold => "bad register threshold",
        })
    }
}

impl std::error::Error for RuleError {}

impl Rule {
    /// Whether the rule is armed (it has a semitone threshold).
    ///
    /// Upstream: `speech_register.zig:24  pub fn on`.
    pub fn on(self) -> bool {
        self.st.is_some()
    }

    /// Checks the rule: all unset is off, a partial set is missing a
    /// threshold, and each set one must be in range.
    ///
    /// Upstream: `speech_register.zig:26  pub fn validate`.
    ///
    /// # Errors
    /// [`RuleError::MissingThreshold`] or [`RuleError::BadThreshold`].
    pub fn validate(self) -> Result<(), RuleError> {
        if self.st.is_none() && self.high.is_none() && self.high_hz.is_none() {
            return Ok(());
        }
        let st = self.st.ok_or(RuleError::MissingThreshold)?;
        let high = self.high.ok_or(RuleError::MissingThreshold)?;
        let hz = self.high_hz.ok_or(RuleError::MissingThreshold)?;
        if !(st.is_finite()
            && st > 0.0
            && high > 0.0
            && high <= 100.0
            && (f64::from(FLOOR_HZ)..=f64::from(CEILING_HZ)).contains(&hz))
        {
            return Err(RuleError::BadThreshold);
        }
        Ok(())
    }
}

/// A sample that is not finite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonFinite;

impl std::fmt::Display for NonFinite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("non-finite sample")
    }
}

impl std::error::Error for NonFinite {}

/// A phrase's opening pitch and the share of its frames above the high cutoff.
struct Phrase {
    opening: f32,
    high: f64,
}

/// Largest qualifying excess in semitones; zero for measured non-trips, none
/// when no comparison can be measured.
///
/// Upstream: `speech_register.zig:41  pub fn jump`.
///
/// # Errors
/// [`NonFinite`] for a non-finite sample.
pub fn jump(pcm: &[f32], sample_rate: u32, rule: Rule) -> Result<Option<f64>, NonFinite> {
    let mut peak: f32 = 0.0;
    for &x in pcm {
        if !x.is_finite() {
            return Err(NonFinite);
        }
        peak = peak.max(x.abs());
    }
    if sample_rate < MIN_RATE || peak == 0.0 {
        return Ok(None);
    }
    let step = (sample_rate / MIN_RATE) as usize;
    let rate = sample_rate as f32 / step as f32;
    let hop: usize = (rate / FRAMES_PER_S as f32) as usize;
    let span = 2 * hop + (rate / FLOOR_HZ) as usize + 2;
    let high_hz: f32 = rule.high_hz.expect("the rule is validated") as f32;
    let mut phrases: Vec<Phrase> = Vec::new();
    let mut run = Run::default();
    let mut quiet: usize = 0;
    let mut x = [0f32; X_LEN];
    let mut at: usize = 0;
    while (at + span) * step <= pcm.len() {
        for (i, v) in x[..span].iter_mut().enumerate() {
            let mut sum: f32 = 0.0;
            for &s in &pcm[(at + i) * step..][..step] {
                sum += s;
            }
            *v = sum / step as f32;
        }
        match pitch(&x[..span], 2 * hop, rate, SILENCE * peak) {
            None => {
                quiet += 1;
                if quiet == REST_FRAMES {
                    run.close(&mut phrases);
                }
            }
            Some(f0) => {
                quiet = 0;
                if run.voiced < OPEN_FRAMES {
                    run.head[run.voiced] = f0;
                }
                run.voiced += 1;
                run.high += usize::from(f0 > high_hz);
            }
        }
        at += hop;
    }
    run.close(&mut phrases);
    if phrases.len() < 2 {
        return Ok(None);
    }
    let mut others = vec![0f32; phrases.len() - 1];
    let mut most: f64 = 0.0;
    for (i, p) in phrases.iter().enumerate().skip(1) {
        if p.high < rule.high.expect("the rule is validated") {
            continue;
        }
        let mut n = 0;
        for (j, q) in phrases.iter().enumerate() {
            if j != i {
                others[n] = q.opening;
                n += 1;
            }
        }
        let excess = 12.0 * (f64::from(p.opening) / f64::from(median(&mut others))).log2();
        if excess >= rule.st.expect("the rule is validated") {
            most = most.max(excess);
        }
    }
    Ok(Some(most))
}

/// The phrase being read: its first voiced pitches, and its voiced and high
/// frame counts.
#[derive(Clone, Copy)]
struct Run {
    head: [f32; OPEN_FRAMES],
    voiced: usize,
    high: usize,
}

impl Default for Run {
    fn default() -> Run {
        Run {
            head: [0.0; OPEN_FRAMES],
            voiced: 0,
            high: 0,
        }
    }
}

impl Run {
    /// Ends the run, kept as a phrase when it voiced a whole opening.
    fn close(&mut self, phrases: &mut Vec<Phrase>) {
        let mut r = std::mem::take(self);
        if r.voiced < OPEN_FRAMES {
            return;
        }
        let share = 100.0 * r.high as f64 / r.voiced as f64;
        phrases.push(Phrase {
            opening: median(&mut r.head),
            high: share,
        });
    }
}

/// Sorts `v` and returns its median.
fn median(v: &mut [f32]) -> f32 {
    v.sort_by(f32::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
}

/// The pitch of `x` at `rate`, cross-correlating its first `width` samples;
/// none when unvoiced or under `quiet`.
fn pitch(x: &[f32], width: usize, rate: f32, quiet: f32) -> Option<f32> {
    let head = &x[..width];
    let mut top: f32 = 0.0;
    for &v in head {
        top = top.max(v.abs());
    }
    if top < quiet {
        return None;
    }
    let lo: usize = (rate / CEILING_HZ) as usize;
    let hi: usize = (rate / FLOOR_HZ) as usize;
    let energy = dot(head, head);
    let mut r = [0f32; R_LEN];
    for lag in lo - 1..hi + 2 {
        let shifted = &x[lag..][..head.len()];
        let e = dot(shifted, shifted);
        r[lag] = if e > 0.0 {
            dot(head, shifted) / (energy * e).sqrt()
        } else {
            0.0
        };
    }
    // Each peak at its parabola's vertex, the higher pitch favoured by the
    // octave cost.
    let mut period: f32 = 0.0;
    let mut height: f32 = 0.0;
    let mut score = f32::NEG_INFINITY;
    for lag in lo..hi + 1 {
        let (before, at, after) = (r[lag - 1], r[lag], r[lag + 1]);
        if at < before || at < after {
            continue;
        }
        let bend = before - 2.0 * at + after;
        let shift = if bend < 0.0 {
            0.5 * (before - after) / bend
        } else {
            0.0
        };
        let peak = at - 0.25 * (before - after) * shift;
        let lags = lag as f32 + shift;
        let s = peak - OCTAVE_COST * lags.log2();
        if s > score {
            score = s;
            period = lags;
            height = peak;
        }
    }
    if height < VOICING {
        None
    } else {
        Some(rate / period)
    }
}

/// The dot product; the eight-lane accumulation mirrors upstream's vector,
/// reduced in lane order.
fn dot(u: &[f32], v: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let mut i = 0;
    while i + 8 <= u.len() {
        for (j, lane) in acc.iter_mut().enumerate() {
            *lane += u[i + j] * v[i + j];
        }
        i += 8;
    }
    let mut sum: f32 = 0.0;
    for lane in acc {
        sum += lane;
    }
    for (&p, &q) in u[i..].iter().zip(&v[i..]) {
        sum += p * q;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the rule's checks.
    #[test]
    fn the_rule_checks_its_thresholds() {
        assert_eq!(Rule::default().validate(), Ok(()));
        assert_eq!(
            Rule {
                st: Some(1.0),
                ..Rule::default()
            }
            .validate(),
            Err(RuleError::MissingThreshold)
        );
        let good = Rule {
            st: Some(1.0),
            high: Some(50.0),
            high_hz: Some(200.0),
        };
        assert_eq!(good.validate(), Ok(()));
        assert!(good.on());
        for bad in [
            Rule {
                st: Some(0.0),
                ..good
            },
            Rule {
                st: Some(f64::NAN),
                ..good
            },
            Rule {
                high: Some(101.0),
                ..good
            },
            Rule {
                high_hz: Some(601.0),
                ..good
            },
            Rule {
                high_hz: Some(74.0),
                ..good
            },
        ] {
            assert_eq!(bad.validate(), Err(RuleError::BadThreshold), "{bad:?}");
        }
    }

    /// Upstream has no walk; the port pins the short, silent and non-finite
    /// cases.
    #[test]
    fn a_short_or_silent_signal_measures_nothing() {
        assert_eq!(jump(&[], 16_000, Rule::default()), Ok(None));
        assert_eq!(jump(&[0.0; 100], 16_000, Rule::default()), Ok(None));
        assert_eq!(jump(&[0.5; 100], 4_000, Rule::default()), Ok(None));
        assert_eq!(jump(&[f32::NAN], 16_000, Rule::default()), Err(NonFinite));
    }

    fn tone(freq: f32, rate: f32, secs: f32) -> Vec<f32> {
        let n = (rate * secs) as usize;
        (0..n)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * freq * i as f32 / rate).sin())
            .collect()
    }

    /// Upstream has no walk; the port pins an octave between two voiced
    /// phrases.
    #[test]
    fn two_phrases_an_octave_apart_trip() {
        let rate = 16_000.0;
        let mut pcm = tone(220.0, rate, 0.5);
        pcm.extend(std::iter::repeat_n(0.0, 8000));
        pcm.extend(tone(440.0, rate, 0.5));
        let rule = Rule {
            st: Some(1.0),
            high: Some(50.0),
            high_hz: Some(100.0),
        };
        let jump = jump(&pcm, 16_000, rule)
            .expect("measured")
            .expect("two phrases");
        assert!((jump - 12.0).abs() < 1.0, "{jump}");
    }
}
