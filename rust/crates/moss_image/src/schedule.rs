//! The denoising schedule: MOSSImageScheduler's timesteps and noise levels,
//! from `scheduler/scheduler_config.json`.
//!
//! Port of `zig/src/families/moss_image/schedule.zig` (194 lines).

/// The scheduler config's settings this family runs; any other option turned
/// on is refused (schedule.zig:5 Config).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub train_steps: u32,
    pub shift: f64,
    pub training_shift: f64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            train_steps: 1000,
            shift: 5.0,
            training_shift: 1.0,
        }
    }
}

/// The schedule's refusals (upstream's error set plus the JSON parse).
#[derive(Debug)]
pub enum Error {
    BadConfig,
    NotMossImageScheduler,
    UnsupportedScheduler,
    BadStepCount,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadConfig => f.write_str("BadConfig"),
            Error::NotMossImageScheduler => f.write_str("NotMossImageScheduler"),
            Error::UnsupportedScheduler => f.write_str("UnsupportedScheduler"),
            Error::BadStepCount => f.write_str("BadStepCount"),
            Error::Json(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

/// The options whose being on changes the schedule or the step
/// (schedule.zig:19).
const REFUSED: [&str; 6] = [
    "use_dynamic_shifting",
    "use_karras_sigmas",
    "use_exponential_sigmas",
    "use_beta_sigmas",
    "invert_sigmas",
    "stochastic_sampling",
];

/// Read `scheduler_config.json`; an option this family does not implement is
/// an error (schedule.zig:11 parse).
///
/// # Errors
/// [`Error::BadConfig`] for a malformed document or value,
/// [`Error::NotMossImageScheduler`] for another class, or
/// [`Error::UnsupportedScheduler`] for a turned-on option.
pub fn parse(text: &[u8]) -> Result<Config, Error> {
    let doc: serde_json::Value = serde_json::from_slice(text)?;
    let o = doc.as_object().ok_or(Error::BadConfig)?;
    match o.get("_class_name").and_then(|v| v.as_str()) {
        Some("MOSSImageScheduler") => {}
        _ => return Err(Error::NotMossImageScheduler),
    }
    for key in REFUSED {
        if let Some(v) = o.get(key) {
            match v {
                serde_json::Value::Bool(on) => {
                    if *on {
                        return Err(Error::UnsupportedScheduler);
                    }
                }
                serde_json::Value::Null => {}
                _ => return Err(Error::BadConfig),
            }
        }
    }
    if let Some(v) = o.get("shift_terminal") {
        match v {
            serde_json::Value::Null => {}
            serde_json::Value::Number(x) => {
                if x.as_f64() != Some(0.0) {
                    return Err(Error::UnsupportedScheduler);
                }
            }
            _ => return Err(Error::BadConfig),
        }
    }
    let mut c = Config::default();
    if let Some(v) = o.get("num_train_timesteps") {
        let n = v.as_u64().ok_or(Error::BadConfig)?;
        if !(2..=1 << 20).contains(&n) {
            return Err(Error::BadConfig);
        }
        c.train_steps = n as u32;
    }
    if let Some(v) = o.get("shift") {
        c.shift = number(v)?;
    }
    if let Some(v) = o.get("training_shift") {
        c.training_shift = number(v)?;
    }
    if c.shift.is_nan() || c.shift <= 0.0 || c.training_shift.is_nan() || c.training_shift <= 0.0
    {
        return Err(Error::BadConfig);
    }
    Ok(c)
}

fn number(v: &serde_json::Value) -> Result<f64, Error> {
    v.as_f64().ok_or(Error::BadConfig)
}

/// `torch.linspace(start, end, count)` in f32 on the CPU: from the start
/// below halfway, from the end after, fused (schedule.zig:57 linspace).
fn linspace(start: f32, end: f32, out: &mut [f32]) {
    if out.len() == 1 {
        out[0] = start;
        return;
    }
    let count = out.len();
    let step = (end - start) / (count - 1) as f32;
    let halfway = count / 2;
    for (i, v) in out.iter_mut().enumerate() {
        *v = if i < halfway {
            step.mul_add(i as f32, start)
        } else {
            (-step).mul_add((count - 1 - i) as f32, end)
        };
    }
}

/// The scheduler's grid: count values from 1 down, shifted by
/// `shift v / (1 + (shift - 1) v)`, in f32 as torch does (schedule.zig:71
/// grid).
fn grid(out: &mut [f32], shift: f64, train_steps: u32) {
    let total = f64::from(train_steps);
    linspace(1.0, (shift / (total + shift - 1.0)) as f32, out);
    let s = shift as f32;
    let s1 = (shift - 1.0) as f32;
    for v in out.iter_mut() {
        *v = s * *v / (1.0 + s1 * *v);
    }
}

/// A schedule: `timesteps` (what the transformer reads) and `sigmas`, one
/// longer, ending at 0 (schedule.zig:80 Schedule).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Schedule {
    pub timesteps: Vec<f32>,
    pub sigmas: Vec<f32>,
}

/// Whether step `at` is past the schedule (schedule.zig:91 past).
pub fn past(s: &Schedule, at: u32) -> bool {
    at as usize >= s.timesteps.len()
}

/// `set_timesteps(steps)`: the shifted grid snapped to the nearest training
/// noise level, repeats dropped (schedule.zig:96 timesteps).
///
/// # Errors
/// [`Error::BadStepCount`] below one step.
pub fn timesteps(c: Config, steps: u32) -> Result<Schedule, Error> {
    if steps < 1 {
        return Err(Error::BadStepCount);
    }
    let total = c.train_steps as usize;
    let mut want = vec![0f32; steps as usize];
    grid(&mut want, c.shift, c.train_steps);
    let mut training = vec![0f32; total];
    grid(&mut training, c.training_shift, c.train_steps);
    training.reverse();
    let mut picked: Vec<f32> = Vec::new();
    for sigma in want {
        // torch.searchsorted (left): the first level at or above sigma,
        // clamped like the scheduler
        let mut upper = 0usize;
        while upper < total && training[upper] < sigma {
            upper += 1;
        }
        upper = upper.min(total - 1);
        let lower = if upper == 0 { 0 } else { upper - 1 };
        let at = if (sigma - training[lower]).abs() <= (training[upper] - sigma).abs() {
            lower
        } else {
            upper
        };
        let level = training[at];
        if picked.last() != Some(&level) {
            picked.push(level);
        }
    }
    let n = picked.len();
    let mut timesteps = Vec::with_capacity(n);
    let mut sigmas = Vec::with_capacity(n + 1);
    let scale = c.train_steps as f32;
    for level in picked {
        sigmas.push(level);
        timesteps.push(level * scale);
    }
    sigmas.push(0.0);
    Ok(Schedule { timesteps, sigmas })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    const RELEASED: &str = r#"{"_class_name": "MOSSImageScheduler", "_diffusers_version": "0.38.0", "base_image_seq_len": 256, "base_shift": 0.5,
 "invert_sigmas": false, "max_image_seq_len": 4096, "max_shift": 1.15, "num_train_timesteps": 1000, "shift": 5.0,
 "shift_terminal": null, "stochastic_sampling": false, "time_shift_type": "exponential", "training_shift": 1.0,
 "use_beta_sigmas": false, "use_dynamic_shifting": false, "use_exponential_sigmas": false, "use_karras_sigmas": false}"#;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Upstream's first walk (schedule.zig:138): the released config parses,
    /// and an unimplemented option is refused.
    #[test]
    fn the_released_config_parses_and_options_are_refused() {
        assert_eq!(parse(RELEASED.as_bytes()).unwrap(), Config::default());
        for (from, to) in [
            ("\"use_karras_sigmas\": false", "\"use_karras_sigmas\": true"),
            ("\"use_dynamic_shifting\": false", "\"use_dynamic_shifting\": true"),
            ("\"invert_sigmas\": false", "\"invert_sigmas\": true"),
            ("\"shift_terminal\": null", "\"shift_terminal\": 0.1"),
            ("\"stochastic_sampling\": false", "\"stochastic_sampling\": true"),
            ("\"use_beta_sigmas\": false", "\"use_beta_sigmas\": true"),
            ("\"use_exponential_sigmas\": false", "\"use_exponential_sigmas\": true"),
        ] {
            let text = RELEASED.replace(from, to);
            assert!(matches!(
                parse(text.as_bytes()),
                Err(Error::UnsupportedScheduler)
            ));
        }
        let other = RELEASED.replace("MOSSImageScheduler", "FlowMatchEulerDiscreteScheduler");
        assert!(matches!(
            parse(other.as_bytes()),
            Err(Error::NotMossImageScheduler)
        ));
        let negative = RELEASED.replace("\"shift\": 5.0", "\"shift\": -1.0");
        assert!(matches!(parse(negative.as_bytes()), Err(Error::BadConfig)));
        assert!(matches!(
            timesteps(Config::default(), 0),
            Err(Error::BadStepCount)
        ));
    }

    /// Upstream's second walk (schedule.zig:159): timesteps and sigmas equal
    /// MOSSImageScheduler's for every recorded case, by SHA-256 of the f32
    /// bytes.
    #[test]
    fn the_schedule_matches_the_recorded_cases() {
        let refs: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/schedule_torch.json")).unwrap();
        let cases = refs["cases"].as_array().unwrap();
        assert!(cases.len() >= 100);
        for case in cases {
            let change = &case["config"];
            let config = Config {
                shift: change["shift"].as_f64().unwrap_or(5.0),
                training_shift: change["training_shift"].as_f64().unwrap_or(1.0),
                train_steps: change["num_train_timesteps"]
                    .as_u64()
                    .map_or(1000, |v| v as u32),
            };
            let steps = case["steps"].as_u64().unwrap() as u32;
            let s = timesteps(config, steps).unwrap();
            assert_eq!(case["count"].as_u64().unwrap() as usize, s.timesteps.len());
            for (ours, want) in [
                (&s.timesteps, case["timesteps"].as_str().unwrap()),
                (&s.sigmas, case["sigmas"].as_str().unwrap()),
            ] {
                let raw: Vec<u8> = ours.iter().flat_map(|v| v.to_ne_bytes()).collect();
                let digest = Sha256::digest(&raw);
                assert_eq!(
                    hex(&digest),
                    want,
                    "{steps} steps, shift {}, training shift {}, {} levels",
                    config.shift,
                    config.training_shift,
                    config.train_steps
                );
            }
        }
    }

    /// Upstream's third walk (schedule.zig:182): a request can be longer than
    /// the schedule; the pass ends on the last level.
    #[test]
    fn a_longer_request_ends_on_the_last_level() {
        for (steps, want) in [(1u32, 1usize), (50, 50), (200, 200), (250, 246)] {
            let s = timesteps(Config::default(), steps).unwrap();
            assert_eq!(want, s.timesteps.len());
            let mut at: u32 = 0;
            // every pass reads timesteps[at] and sigmas[at + 1]
            while !past(&s, at) {
                assert!((at as usize) + 1 < s.sigmas.len());
                at += 1;
            }
            assert_eq!(want, at as usize);
        }
    }
}
