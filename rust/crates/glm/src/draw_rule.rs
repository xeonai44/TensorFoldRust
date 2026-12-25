//! The GLM head's draw rules: types the family and the host references share, Metal-free (gpu_full's contract).
//!
//! Port of `zig/src/families/glm/draw_rule.zig` (169 lines). `windowDraws`
//! takes each window's `(sampling, positions)` pair as a safe Rust shape instead
//! of dereferencing `lanes.backend.Window.stream`; `envSampling` takes an
//! injectable getter.

use tensorfold_lanes::backend::Window;
use tensorfold_lanes::Sampling;

/// A sampled row's keyed draw: the binding adapter reads it through lanes.gpu_rule.rule (one rule a row).
///
/// Upstream: `draw_rule.zig:6  pub const Rule`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub position: u32, // this row's absolute token position: the noise is keyed by (seed, position, id)
    pub top_k: u32,    // 0: off (the whole vocabulary races)
    pub inv_t: f32,
    pub top_p: f32,
    pub near: f32,
    pub min_log: f32,
    pub vocab: u32,
}

impl Default for Rule {
    fn default() -> Rule {
        Rule::greedy(0)
    }
}

impl Rule {
    /// A row's absolute position no pass row ever has: the shader draws that row greedily (argmax).
    pub const GREEDY_POSITION: u32 = 0xFFFF_FFFF;

    /// The greedy row's rule: the shader's argmax over the row's `vocab` bf16 logits, glm_argmax's tie rule.
    ///
    /// Upstream: `draw_rule.zig:19  pub fn greedy`.
    pub fn greedy(vocab: u32) -> Rule {
        Rule {
            seed_lo: 0,
            seed_hi: 0,
            position: Self::GREEDY_POSITION,
            top_k: 0,
            inv_t: 1.0,
            top_p: 1.0,
            near: 20.0,
            min_log: 0.0,
            vocab,
        }
    }

    /// Whether this rule draws greedily (the host's and the shader's shared marker).
    ///
    /// Upstream: `draw_rule.zig:27  pub fn isGreedy`.
    pub fn is_greedy(r: Rule) -> bool {
        r.position == Self::GREEDY_POSITION
    }

    /// Upstream's method form (for call sites that expect `rule.isGreedy()`).
    pub fn is_greedy_row(&self) -> bool {
        Self::is_greedy(*self)
    }
}

/// The lane core's max_rows (state.zig's 16), mirrored here so this file stays Metal-free.
pub const MAX_ROWS: usize = 16;

/// A pass's draw rules, one a row in row order; rows past `n` draw greedily (argmax, lowest id).
///
/// Upstream: `draw_rule.zig:41  pub const Draws`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draws {
    pub rules: [Rule; MAX_ROWS], // the lane core's widest shared pass
    pub n: usize,
}

impl Default for Draws {
    fn default() -> Draws {
        Draws {
            rules: [Rule::greedy(0); MAX_ROWS],
            n: 0,
        }
    }
}

impl Draws {
    /// Row `r`'s draw: its rule, or greedy when `r` is past the filled rules.
    ///
    /// Upstream: `draw_rule.zig:46  pub fn at`.
    pub fn at(&self, r: usize) -> Option<Rule> {
        if r < self.n { Some(self.rules[r]) } else { None }
    }

    /// Row `r` draws sampled: its rule is filled and is not the greedy marker.
    ///
    /// Upstream: `draw_rule.zig:51  pub fn sampled`.
    pub fn sampled(&self, r: usize) -> bool {
        r < self.n && !Rule::is_greedy(self.rules[r])
    }
}

/// Upstream: `draw_rule.zig:58  pub const Header`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Header {
    pub n: u32,
    pub pad: [u32; 3],
}

/// The exact buffer-1 payload shared by production dispatch and the synthetic device gate.
///
/// Upstream: `draw_rule.zig:62  pub const Payload`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Payload {
    pub header: Header,
    pub rules: [Rule; MAX_ROWS],
}

impl Payload {
    /// Upstream: `draw_rule.zig:66  pub fn init`.
    pub fn init(draws: Option<&Draws>, rows: usize, vocab: u32) -> Payload {
        assert!(rows > 0 && rows <= MAX_ROWS && vocab > 0);
        let mut p = Payload {
            header: Header {
                n: rows as u32,
                pad: [0; 3],
            },
            rules: [Rule::greedy(vocab); MAX_ROWS],
        };
        if let Some(d) = draws {
            for (r, slot) in p.rules.iter_mut().take(rows).enumerate() {
                if let Some(rule) = d.at(r) {
                    assert!(
                        rule.vocab == vocab,
                        "glm head: draw vocabulary {} differs from head vocabulary {vocab}",
                        rule.vocab
                    );
                    *slot = rule;
                }
            }
        }
        p
    }

    /// Copy a contiguous dispatch run into row zero, with initialized unused rows.
    ///
    /// Upstream: `draw_rule.zig:77  pub fn run`.
    pub fn run(&self, start: usize, count: usize) -> Payload {
        assert!(count > 0 && start + count <= self.header.n as usize);
        let mut out = Payload {
            header: Header {
                n: count as u32,
                pad: [0; 3],
            },
            rules: [Rule::greedy(self.rules[start].vocab); MAX_ROWS],
        };
        out.rules[..count].copy_from_slice(&self.rules[start..start + count]);
        out
    }

    /// Upstream: `draw_rule.zig:84  pub fn sampled`.
    pub fn sampled(&self) -> bool {
        self.rules[..self.header.n as usize]
            .iter()
            .any(|rule| !Rule::is_greedy(*rule))
    }
}

/// A prompt head projects one output row, keyed at the full prompt length even after cache restoration.
///
/// Upstream: `draw_rule.zig:96  pub fn promptDraws`.
pub fn prompt_draws(s: Option<Sampling>, position: u32, vocab: u32) -> Draws {
    let mut d = Draws::default();
    if let Some(p) = s {
        if p.temperature > 0.0 {
            d.rules[0] = rule_of(p, position, vocab);
            d.n = 1;
        }
    }
    d
}

/// Populate every shared row from its stream, including explicit greedy rows.
///
/// Upstream: `draw_rule.zig:106  pub fn windowDraws` — the port reads each
/// window's sampling through safe accessors (see [`window_draws_from`] for
/// windows whose stream is a raw pointer, as `lanes::backend::Window` holds).
pub fn window_draws<'a>(
    windows: impl IntoIterator<Item = (Option<Sampling>, &'a [u64])>,
    vocab: u32,
) -> Draws {
    let mut d = Draws::default();
    for (sampling, positions) in windows {
        assert!(d.n + positions.len() <= MAX_ROWS);
        for &pos in positions {
            d.rules[d.n] = match sampling {
                Some(p) if p.temperature > 0.0 => rule_of(p, pos as u32, vocab),
                _ => Rule::greedy(vocab),
            };
            d.n += 1;
        }
    }
    d
}

/// [`window_draws`] over `lanes::backend::Window`s (each row's absolute positions in order).
///
/// Upstream: `draw_rule.zig:106  pub fn windowDraws` takes the windows slice.
///
/// # Safety
/// Every `Window::stream` must point to a live stream for the call (the lanes
/// host's invariant: streams stay alive and boxed until removed), as upstream
/// dereferences the same pointer.
pub unsafe fn window_draws_from(windows: &[Window<'_>], vocab: u32) -> Draws {
    let mut d = Draws::default();
    for w in windows {
        assert!(w.positions.len() == w.rows() && d.n + w.rows() <= MAX_ROWS);
        // SAFETY: the caller guarantees the stream outlives this call; we only
        // read its sampling setting.
        let sampling = unsafe { (*w.stream).sampling };
        for &pos in w.positions {
            d.rules[d.n] = match sampling {
                Some(p) if p.temperature > 0.0 => rule_of(p, pos as u32, vocab),
                _ => Rule::greedy(vocab),
            };
            d.n += 1;
        }
    }
    d
}

/// The keyed rule `s`'s head draws a row with at `position`.
///
/// Upstream: `draw_rule.zig:125  pub fn ruleOf` (via `lanes.gpu_rule.rule`,
/// whose `inv_t` floors temperature at 1e-6 and whose `min_log` is ln(min_p)).
pub fn rule_of(s: Sampling, position: u32, vocab: u32) -> Rule {
    let inv_t = (1.0 / s.temperature.max(1e-6)) as f32;
    Rule {
        seed_lo: s.seed as u32,
        seed_hi: (s.seed >> 32) as u32,
        position,
        top_k: s.top_k,
        inv_t,
        top_p: s.top_p as f32,
        near: 20.0,
        min_log: s.min_log() as f32,
        vocab,
    }
}

/// The standalone pass's rules at `position`: `n` rules, positions advancing by one.
///
/// Upstream: `draw_rule.zig:139  pub fn rulesFor`.
pub fn rules_for(p: Sampling, position: u32, vocab: u32, n: u32) -> Draws {
    let mut d = Draws::default();
    let count = (n as usize).min(MAX_ROWS);
    for (r, slot) in d.rules.iter_mut().take(count).enumerate() {
        *slot = rule_of(p, position + r as u32, vocab);
    }
    d.n = count;
    d
}

/// The sampling parser's refusals (draw_rule.zig's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingError {
    BadSampling,
    MissingSamplingField,
}

impl std::fmt::Display for SamplingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SamplingError::BadSampling => "BadSampling",
            SamplingError::MissingSamplingField => "MissingSamplingField",
        })
    }
}

impl std::error::Error for SamplingError {}

/// Parse GLM_SAMPLING=seed,temperature,top_k,top_p,min_p; zero temperature is greedy and zero top_k is off.
///
/// Upstream: `draw_rule.zig:149  pub fn parseSampling`.
pub fn parse_sampling(text: &str) -> Result<Sampling, SamplingError> {
    let mut it = text.split(',');
    let seed_field = it.next().ok_or(SamplingError::MissingSamplingField)?;
    let seed: u64 = seed_field.parse().map_err(|_| SamplingError::BadSampling)?;
    let temperature: f64 = match it.next() {
        Some(v) => v.parse().map_err(|_| SamplingError::BadSampling)?,
        None => 1.0,
    };
    let top_k: u32 = match it.next() {
        Some(v) => v.parse().map_err(|_| SamplingError::BadSampling)?,
        None => 0,
    };
    let top_p: f64 = match it.next() {
        Some(v) => v.parse().map_err(|_| SamplingError::BadSampling)?,
        None => 1.0,
    };
    let min_p: f64 = match it.next() {
        Some(v) => v.parse().map_err(|_| SamplingError::BadSampling)?,
        None => 0.0,
    };
    if it.next().is_some() {
        return Err(SamplingError::BadSampling); // a sixth field: not a silently rounded value
    }
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(SamplingError::BadSampling);
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(SamplingError::BadSampling);
    }
    if !min_p.is_finite() || min_p < 0.0 || min_p >= 1.0 {
        return Err(SamplingError::BadSampling);
    }
    Ok(Sampling {
        seed,
        temperature,
        top_k,
        top_p,
        min_p,
    })
}

/// The standalone engine's sampling environment value, or null when unset; malformed values are a load error.
///
/// Upstream: `draw_rule.zig:166  pub fn envSampling` — the pointer walk is the
/// caller's injectable getter (tests pass a closure, production reads the
/// process environment through the shared registry).
pub fn env_sampling(
    get: impl FnOnce(&str) -> Option<String>,
) -> Result<Option<Sampling>, SamplingError> {
    let Some(v) = get("GLM_SAMPLING") else {
        return Ok(None);
    };
    parse_sampling(&v).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_glm_rule_mirrors_the_host_references_plan_inputs_at_the_same_position() {
        // upstream draw_test.zig:11
        let s = Sampling {
            seed: 0x1234_5678_9ABC_DEF0,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
        };
        let rule = rule_of(s, 4096, 154880);
        assert_eq!(s.seed as u32, rule.seed_lo);
        assert_eq!((s.seed >> 32) as u32, rule.seed_hi);
        assert_eq!(4096, rule.position);
        assert_eq!(1.0f32 / 0.7f32, rule.inv_t);
        assert_eq!(0.9f32, rule.top_p);
        assert_eq!(s.min_log() as f32, rule.min_log);
        assert_eq!(40, rule.top_k);
        assert_eq!(154880, rule.vocab);
    }

    #[test]
    fn the_glm_rules_fields_are_the_metal_payloads_order() {
        // upstream draw_test.zig:29
        assert_eq!(36, std::mem::size_of::<Rule>());
        assert_eq!(0, std::mem::offset_of!(Rule, seed_lo));
        assert_eq!(4, std::mem::offset_of!(Rule, seed_hi));
        assert_eq!(8, std::mem::offset_of!(Rule, position));
        assert_eq!(12, std::mem::offset_of!(Rule, top_k));
        assert_eq!(16, std::mem::offset_of!(Rule, inv_t));
        assert_eq!(20, std::mem::offset_of!(Rule, top_p));
        assert_eq!(24, std::mem::offset_of!(Rule, near));
        assert_eq!(28, std::mem::offset_of!(Rule, min_log));
        assert_eq!(32, std::mem::offset_of!(Rule, vocab));
        let rule = rule_of(
            Sampling {
                seed: 1,
                temperature: 1.0,
                top_k: 7,
                top_p: 0.5,
                min_p: 0.1,
            },
            3,
            2048,
        );
        let words: [u32; 9] = [
            rule.seed_lo,
            rule.seed_hi,
            rule.position,
            rule.top_k,
            rule.inv_t.to_bits(),
            rule.top_p.to_bits(),
            rule.near.to_bits(),
            rule.min_log.to_bits(),
            rule.vocab,
        ];
        assert_eq!(1, words[0]);
        assert_eq!(0, words[1]);
        assert_eq!(3, words[2]);
        assert_eq!(7, words[3]);
        assert_eq!(2048, words[8]);
    }

    #[test]
    fn a_greedy_markers_row_argmaxes_and_rule_offs_rows_never_carry_one() {
        // upstream draw_test.zig:47
        let rule = rule_of(
            Sampling {
                seed: 2,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
            },
            9,
            512,
        );
        assert!(!Rule::is_greedy(rule));
        let greedy = Rule::greedy(512);
        assert!(Rule::is_greedy(greedy));
        assert_eq!(Rule::GREEDY_POSITION, greedy.position);
        assert_eq!(512, greedy.vocab);
    }

    #[test]
    fn draws_at_reads_each_rows_rule_and_falls_back_to_greedy_past_n() {
        // upstream draw_test.zig:57
        let mut d = Draws::default();
        d.rules[0] = rule_of(
            Sampling {
                seed: 1,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
            },
            7,
            100,
        );
        d.rules[1] = rule_of(
            Sampling {
                seed: 2,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
            },
            8,
            100,
        );
        d.n = 2;
        assert_eq!(7, d.at(0).unwrap().position);
        assert_eq!(8, d.at(1).unwrap().position);
        assert_eq!(None, d.at(2));
        assert_eq!(None, d.at(1000));
        assert!(d.sampled(0) && d.sampled(1) && !d.sampled(2));
    }

    #[test]
    fn the_prompts_first_token_rule_sits_in_row_zero_keyed_at_the_prompt_length() {
        // upstream draw_test.zig:77
        const P: u32 = 33;
        let d = prompt_draws(
            Some(Sampling {
                seed: 5,
                temperature: 0.8,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
            }),
            P,
            2048,
        );
        let first = d.at(0).unwrap();
        assert_eq!(P, first.position);
        assert!(!Rule::is_greedy(first));
        assert_eq!(1, d.n);
    }

    #[test]
    fn a_windows_rules_fill_every_row_sampled_streams_their_rule_greedy_streams_the_marker() {
        // upstream draw_test.zig:90 (safe window shape)
        let positions = [11u64, 12, 13];
        let sampled = Sampling {
            seed: 3,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        };
        let d = window_draws(
            [(Some(sampled), &positions[0..2]), (None, &positions[2..3])],
            154880,
        );
        assert_eq!(3, d.n);
        assert!(d.sampled(0));
        assert!(d.sampled(1));
        assert!(!d.sampled(2));
        assert_eq!(11, d.at(0).unwrap().position);
        assert_eq!(12, d.at(1).unwrap().position);
        assert!(Rule::is_greedy(d.at(2).unwrap()));
    }

    #[test]
    fn the_configuration_parser_rejects_malformed_values_instead_of_sampling_them() {
        // upstream draw_test.zig:118
        assert_eq!(
            Err(SamplingError::BadSampling),
            parse_sampling("1,inf,0,1,0")
        );
        assert_eq!(
            Err(SamplingError::BadSampling),
            parse_sampling("1,1,0,2,0")
        );
        assert_eq!(
            Err(SamplingError::BadSampling),
            parse_sampling("1,1,0,1,1.5")
        );
        assert_eq!(0.0, parse_sampling("1,0,0,1,0").unwrap().temperature);
        assert_eq!(
            Err(SamplingError::BadSampling),
            parse_sampling("1,-1,0,1,0")
        );
        assert_eq!(
            Err(SamplingError::BadSampling),
            parse_sampling("1,1,0,0,0")
        );
        assert_eq!(
            Err(SamplingError::BadSampling),
            parse_sampling("1,1,0,1,1")
        );
        assert_eq!(
            Err(SamplingError::BadSampling),
            parse_sampling("1,1,0,1,0,9")
        );
        assert_eq!(
            Err(SamplingError::BadSampling),
            parse_sampling("x,1,0,1,0")
        );
        assert_eq!(
            Err(SamplingError::BadSampling),
            parse_sampling("1,nan,0,1,0")
        );
        assert_eq!(
            Err(SamplingError::BadSampling),
            parse_sampling("1,1,0,inf,0")
        );
        let full = parse_sampling("123,0.7,40,0.9,0.05").unwrap();
        assert_eq!(123, full.seed);
        assert_eq!(0.7, full.temperature);
        assert_eq!(40, full.top_k);
        assert_eq!(0.9, full.top_p);
        assert_eq!(0.05, full.min_p);
        let defaults = parse_sampling("7").unwrap();
        assert_eq!(1.0, defaults.temperature);
        assert_eq!(0, defaults.top_k);
        assert_eq!(1.0, defaults.top_p);
        assert_eq!(0.0, defaults.min_p);
    }

    #[test]
    fn the_seeded_rule_covers_both_halves_of_the_64_bit_seed() {
        // upstream draw_test.zig:166
        let hi = Sampling {
            seed: 0x8000_0000_0000_0001,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        };
        let rule = rule_of(hi, 1, 2048);
        assert_eq!(1, rule.seed_lo);
        assert_eq!(0x8000_0000, rule.seed_hi);
        let lo = Sampling {
            seed: 3,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        };
        let rule_lo = rule_of(lo, 1, 2048);
        assert_eq!(3, rule_lo.seed_lo);
        assert_eq!(0, rule_lo.seed_hi);
    }

    #[test]
    fn standalone_rules_for_advances_one_position_a_row_and_fills_only_the_windows_rows() {
        // upstream draw_test.zig:180
        let s = Sampling {
            seed: 0xABCD,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        };
        let d = rules_for(s, 100, 154880, 4);
        assert_eq!(4, d.n);
        for r in 0..4 {
            assert_eq!(100 + r as u32, d.at(r).unwrap().position);
        }
        assert_eq!(None, d.at(4));
    }

    #[test]
    fn production_payload_initializes_trailing_rows_and_preserves_sampled_rules() {
        // upstream draw_test.zig:190
        let d = prompt_draws(
            Some(Sampling {
                seed: 9,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
            }),
            4096,
            2049,
        );
        let p = Payload::init(Some(&d), 4, 2049);
        assert_eq!(4, p.header.n);
        assert_eq!(16, std::mem::offset_of!(Payload, rules));
        assert_eq!(592, std::mem::size_of::<Payload>());
        assert!(p.sampled());
        assert_eq!(4096, p.rules[0].position);
        for rule in &p.rules[1..] {
            assert!(Rule::is_greedy(*rule));
        }
        let greedy = Payload::init(None, 4, 2049);
        assert!(!greedy.sampled());
    }

    #[test]
    fn production_prompt_construction_treats_explicit_zero_temperature_as_greedy() {
        // upstream draw_test.zig:207
        let s = parse_sampling("7,0,0,1,0").unwrap();
        let d = prompt_draws(Some(s), 17, 3);
        assert_eq!(0, d.n);
        assert_eq!(None, d.at(0));
    }

    #[test]
    fn dispatch_runs_copy_only_their_own_rows_at_every_offset() {
        // upstream draw_test.zig:231
        let sample = Sampling {
            seed: 77,
            temperature: 0.7,
            top_k: 0,
            top_p: 0.75,
            min_p: 0.05,
        };
        let mut d = rules_for(sample, 4000, 2048, MAX_ROWS as u32);
        d.rules[1] = Rule::greedy(2048);
        let payload = Payload::init(Some(&d), MAX_ROWS, 2048);
        for start in 0..MAX_ROWS {
            for count in 1..=MAX_ROWS - start {
                let run = payload.run(start, count);
                assert_eq!(count as u32, run.header.n);
                assert_eq!(
                    &payload.rules[start..start + count],
                    &run.rules[..count]
                );
                for rule in &run.rules[count..] {
                    assert!(Rule::is_greedy(*rule));
                }
            }
        }
    }

    #[test]
    fn successive_single_target_rows_match_window_rules_at_the_same_absolute_positions() {
        // upstream draw_test.zig:263
        let sample = Sampling {
            seed: 0x1234_5678_9ABC_DEF0,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
        };
        let positions = [129u64, 130, 131, 132];
        let window = window_draws([(Some(sample), &positions[..])], 2048);
        for (row, &pos) in positions.iter().enumerate() {
            let single = prompt_draws(Some(sample), pos as u32, 2048);
            assert_eq!(window.rules[row], single.rules[0]);
        }
    }
}
