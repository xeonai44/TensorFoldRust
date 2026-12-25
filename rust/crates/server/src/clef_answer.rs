//! System One answers from Clef's logits (`systemone_answer`): an FP32 softmax
//! per question, Python's round(x, 4).
//!
//! Port of `zig/src/server/clef_answer.zig` (118 lines).

use crate::clef_encode::{self as enc, Criteria, Field, Question, Record};
use serde_json::{Map, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    OutOfMemory,
    NonFinite,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

/// `logits.float().softmax(-1)`: BF16 bits widened to FP32, exp(x - max) /
/// sum in FP32; a non-finite logit refused.
pub fn probabilities(logits: &[u16], out: &mut [f32]) -> Result<(), Error> {
    let mut m = f32::NEG_INFINITY;
    for (&b, o) in logits.iter().zip(out.iter_mut()) {
        *o = f32::from_bits(u32::from(b) << 16);
        if !o.is_finite() {
            return Err(Error::NonFinite);
        }
        if *o > m {
            m = *o;
        }
    }
    let mut s = 0.0f32;
    for o in out.iter_mut() {
        *o = (*o - m).exp();
        s += *o;
    }
    for o in out.iter_mut() {
        *o /= s;
    }
    Ok(())
}

/// Python's `round(x, 4)`: the double's exact binary value scaled by 10,000
/// in u128, rounded half to even, divided.
pub fn round4(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let bits: u64 = x.abs().to_bits();
    let biased = (bits >> 52) as i32;
    let e = (if biased == 0 { 1 } else { biased }) - 1075;
    // an exponent of 0 or more is an integer already; exact while r stays
    // below 2^53 (|x| under 9e11)
    if e >= 0 {
        return x;
    }
    let m: u128 = u128::from(bits & ((1u64 << 52) - 1))
        | if biased == 0 {
            0
        } else {
            u128::from(1u64 << 52)
        };
    let y = m * 10_000; // under 2^67
    let mut r: u128 = 0;
    if e > -128 {
        let s = (-e) as u32;
        let q = y >> s;
        let rem = y & ((1u128 << s) - 1);
        let half = 1u128 << (s - 1);
        r = q + u128::from(rem > half || (rem == half && q & 1 == 1));
    }
    // r and 10,000 are exact doubles, so the one IEEE division gives the
    // double nearest r / 10^4, as Python's does
    (r as f64 / 10_000.0).copysign(x)
}

fn prob(q: &Question, probs: &[f32], id: &str) -> f64 {
    for (o, &p) in q.option_ids.iter().zip(probs) {
        if o == id {
            return f64::from(p);
        }
    }
    unreachable!("every request-order id is one of the question's options")
}

/// One question's answer: noul's P(true); choice's first best option in
/// request order; score's expected level.
pub fn answer(f: &Field, q: &Question, probs: &[f32]) -> Value {
    let mut o = Map::new();
    let kind = match f.kind() {
        enc::Kind::Noul => "noul",
        enc::Kind::Choice => "choice",
        enc::Kind::Score => "score",
    };
    o.insert("type".into(), Value::String(kind.into()));
    match &f.criteria {
        Criteria::Noul(_) => {
            o.insert(
                "noul".into(),
                Value::from(round4(prob(q, probs, "true"))),
            );
        }
        Criteria::Choice(crit) => {
            let mut best = crit.keys().next().expect("choice non-empty");
            for k in crit.keys() {
                if prob(q, probs, k) > prob(q, probs, best) {
                    best = k;
                }
            }
            o.insert("choice".into(), Value::String(best.clone()));
            o.insert(
                "confidence".into(),
                Value::from(round4(prob(q, probs, best))),
            );
            let mut p = Map::new();
            for k in crit.keys() {
                p.insert(k.clone(), Value::from(round4(prob(q, probs, k))));
            }
            o.insert("probabilities".into(), Value::Object(p));
        }
        Criteria::Score(levels) => {
            // levels are the encoding order "0" to "n-1", so probs[i] is
            // level i's
            let mut expected: f64 = 0.0;
            let mut top = f64::from(probs[0]);
            let mut legend = Map::new();
            let mut p = Map::new();
            for (i, (level, &v)) in levels.iter().zip(probs).enumerate() {
                let name = i.to_string();
                expected += i as f64 * f64::from(v);
                top = top.max(f64::from(v));
                legend.insert(name.clone(), level.clone());
                p.insert(name, Value::from(round4(f64::from(v))));
            }
            o.insert("score".into(), Value::from(round4(expected)));
            o.insert("confidence".into(), Value::from(round4(top)));
            o.insert("legend".into(), Value::Object(legend));
            o.insert("probabilities".into(), Value::Object(p));
        }
    }
    Value::Object(o)
}

/// `"raw": true`: each option's unrounded probability, in encoding order.
pub fn raw(q: &Question, probs: &[f32]) -> Value {
    let mut o = Map::new();
    let kind = match q.kind {
        enc::Kind::Noul => "noul",
        enc::Kind::Choice => "choice",
        enc::Kind::Score => "score",
    };
    o.insert("type".into(), Value::String(kind.into()));
    o.insert(
        "options".into(),
        Value::Array(
            q.option_ids
                .iter()
                .map(|id| Value::String(id.clone()))
                .collect(),
        ),
    );
    o.insert(
        "probs".into(),
        Value::Array(probs.iter().map(|&p| Value::from(f64::from(p))).collect()),
    );
    Value::Object(o)
}

/// The response body: `model` echoed, answers in request order, usage;
/// `logits` holds every option in encoding order.
pub fn body(
    model: &Value,
    fields: &[Field],
    rec: &Record,
    logits: &[u16],
    with_raw: bool,
) -> Result<Value, Error> {
    let mut answers = Map::new();
    let mut raws = Map::new();
    let mut at = 0usize;
    for (f, q) in fields.iter().zip(rec.questions.iter()) {
        let n = q.option_ids.len();
        let mut probs = vec![0f32; n];
        probabilities(&logits[at..][..n], &mut probs)?;
        at += n;
        answers.insert(f.id.clone(), answer(f, q, &probs));
        if with_raw {
            raws.insert(f.id.clone(), raw(q, &probs));
        }
    }
    debug_assert_eq!(at, logits.len());
    let mut usage = Map::new();
    usage.insert("input_tokens".into(), Value::from(rec.ids.len() as i64));
    usage.insert("output_tokens".into(), Value::from(0));
    let mut out = Map::new();
    out.insert("model".into(), model.clone());
    out.insert("answers".into(), Value::Object(answers));
    out.insert("usage".into(), Value::Object(usage));
    if with_raw {
        out.insert("raw".into(), Value::Object(raws));
    }
    Ok(Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_float(raw: &str) -> f64 {
        let (neg, rest) = raw.strip_prefix('-').map_or((false, raw), |r| (true, r));
        let rest = rest.strip_prefix("0x").expect("hex float");
        let (mantissa, exp) = rest.split_once('p').expect("exponent");
        let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let mut value = 0.0f64;
        for c in int_part.chars().chain(frac_part.chars()) {
            value = value * 16.0 + c.to_digit(16).expect("hex digit") as f64;
        }
        let fraction_bits = 4 * frac_part.len() as i32;
        let exp: i32 = exp.parse::<i32>().expect("decimal exponent") - fraction_bits;
        // Multiplication by an exact power of two is exact (including
        // subnormals), so `value << exp` is the intended binary float.
        let out = value * 2f64.powi(exp);
        if neg {
            -out
        } else {
            out
        }
    }

    /// Mirrors `clef_answer_test.zig:10`.
    #[test]
    fn clef_answer_round4_is_pythons_round_x_4_on_the_doubles_exact_value_ties_to_even() {
        let cases: [(&str, f64); 38] = [
            ("0x1.0000000000000p-5", 0.0312),
            ("0x1.a36e2eb1c432dp-15", 0.0001),
            ("0x1.a36e2eb1c432cp-15", 0.0),
            ("0x1.a36e2eb1c432ep-15", 0.0001),
            ("0x1.3a92a30553261p-13", 0.0001),
            ("0x1.0624dd2f1a9fcp-12", 0.0003),
            ("0x1.fff972474538fp-1", 1.0),
            ("0x1.fff972474538ep-1", 0.9999),
            ("0x1.0000000000000p-1", 0.5),
            ("1.0", 1.0),
            ("0.0", 0.0),
            ("0x1.f9a6b50b0f27cp-4", 0.1235),
            ("0x1.a358b522e2024p-15", 0.0),
            ("0x1.0001a36e2eb1cp+1", 2.0),
            ("0x1.1fff972474539p+3", 9.0),
            ("0x1.2000000000000p+2", 4.5),
            ("0x1.56e1fc2f8f359p-997", 0.0),
            ("0x0.0000000000001p-1022", 0.0),
            ("0x1.999999999999ap-4", 0.1),
            ("0x1.3333333333334p-2", 0.3),
            ("-0x1.a36e2eb1c432dp-15", -0.0001),
            ("-0x1.0000000000000p-5", -0.0312),
            ("0x1.4b9ad00000000p-2", 0.3238),
            ("0x1.34f06a0000000p-3", 0.1508),
            ("0x1.4d47480000000p-1", 0.6509),
            ("0x1.28b2f40000000p-4", 0.0724),
            ("0x1.125f200000000p-1", 0.5359),
            ("0x1.7677280000000p-2", 0.3657),
            ("0x1.db20900000000p-5", 0.058),
            ("0x1.03ce9e0000000p-1", 0.5074),
            ("0x1.332a180000000p-5", 0.0375),
            ("0x1.bc0d9e0000000p-2", 0.4336),
            ("0x1.1e20b80000000p-4", 0.0699),
            ("0x1.738f7e0000000p-4", 0.0907),
            ("0x1.e90bcd0000000p+1", 3.8207),
            ("0x1.dc444f4000000p+2", 7.4417),
            ("0x1.1d3d5e4000000p+0", 1.1142),
            ("0x1.012bd92000000p+1", 2.0092),
        ];
        for (input, want) in cases {
            let got = round4(if input.contains('p') { hex_float(input) } else { input.parse().unwrap() });
            assert_eq!(got.to_bits(), want.to_bits(), "round4({input}) = {got}, want {want}");
        }
        assert!(round4(hex_float("-0x1.0000000000000p-20")).is_sign_negative());
    }

    /// Mirrors `clef_answer_test.zig:47`.
    #[test]
    fn clef_answer_the_softmax_widens_bf16_to_fp32_sums_to_one_and_refuses_non_finite_logits() {
        let mut p = [0f32; 4];
        probabilities(&[0x3f80, 0x3f80, 0x3f80, 0x3f80], &mut p).unwrap();
        for x in p {
            assert_eq!(x, 0.25);
        }
        probabilities(&[0x0000, 0x3f80, 0xc000, 0x4040], &mut p).unwrap();
        assert!(p[3] > p[1] && p[1] > p[0] && p[0] > p[2]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        for bad in [0x7f80u16, 0xff80, 0x7fc0] {
            assert_eq!(probabilities(&[0x3f80, bad], &mut p[..2]), Err(Error::NonFinite));
        }
    }

    /// A record whose questions carry only option ids, as `body` reads them.
    fn record(fields: &[Field]) -> Record {
        let qs: Vec<Question> = fields
            .iter()
            .map(|f| {
                let opts = enc::options(&f.criteria);
                let ids = opts.iter().map(|o| o.id.clone()).collect();
                Question {
                    id: f.id.clone(),
                    kind: f.kind(),
                    span: [0, 1],
                    options: Vec::new(),
                    option_ids: ids,
                }
            })
            .collect();
        Record {
            ids: vec![1, 2, 3, 4, 5],
            questions: qs,
            state_rows: 1,
        }
    }

    fn reply(questions: &str, logits: &[u16], with_raw: bool) -> Result<String, Error> {
        let v = crate::json_parse::parse_text(questions.as_bytes()).expect("json");
        let fields = enc::fields(&v).map_err(|()| Error::NonFinite)?;
        let body = body(&Value::String("clef".into()), &fields, &record(&fields), logits, with_raw)?;
        Ok(crate::json::stringify(&body, &crate::json_write::Options { ascii: false, compact: true }))
    }

    /// Mirrors `clef_answer_test.zig:98`.
    #[test]
    fn clef_answer_request_order_the_first_best_option_on_a_tie_score_sums_and_the_003125_tie() {
        // choice "c": encoding order a, b, z; request order z, b, a; b and a
        // tie and b comes first in the request
        let questions = "{\"n\":{\"type\":\"noul\"},\"c\":{\"type\":\"choice\",\"criteria\":{\"z\":\"Z\",\"b\":\"B\",\"a\":\"A\"}},\"s\":{\"type\":\"score\",\"criteria\":[\"lo\",\"mid\",\"hi\",\"top\"]}}";
        let logits = [0x0000u16, 0x0000, 0x3f80, 0x3f80, 0xc2c8, 0x0000, 0x0000, 0x0000, 0x0000];
        let want = "{\"model\":\"clef\",\"answers\":{\"n\":{\"type\":\"noul\",\"noul\":0.5},\"c\":{\"type\":\"choice\",\"choice\":\"b\",\"confidence\":0.5,\"probabilities\":{\"z\":0.0,\"b\":0.5,\"a\":0.5}},\"s\":{\"type\":\"score\",\"score\":1.5,\"confidence\":0.25,\"legend\":{\"0\":\"lo\",\"1\":\"mid\",\"2\":\"hi\",\"3\":\"top\"},\"probabilities\":{\"0\":0.25,\"1\":0.25,\"2\":0.25,\"3\":0.25}}},\"usage\":{\"input_tokens\":5,\"output_tokens\":0}}";
        assert_eq!(reply(questions, &logits, false).unwrap(), want);
        // 32 equal options: each probability is 0.03125 exactly, which Python
        // rounds to 0.0312
        let mut many = String::from("{\"q\":{\"type\":\"choice\",\"criteria\":{");
        for i in 0..32 {
            if i > 0 {
                many.push(',');
            }
            many.push_str(&format!("\"o{:02}\":null", 31 - i));
        }
        many.push_str("}}}");
        let flat = [0x4000u16; 32];
        let text = reply(&many, &flat, true).unwrap();
        assert!(text.contains("\"choice\":\"o31\",\"confidence\":0.0312,\"probabilities\":{\"o31\":0.0312,"));
        assert!(text.contains("\"raw\":{\"q\":{\"type\":\"choice\",\"options\":[\"o00\",\"o01\","));
        assert!(text.contains("\"probs\":[0.03125,0.03125,"));
    }

    /// Mirrors `clef_answer_test.zig:129`.
    #[test]
    fn clef_answer_a_strict_maximum_wins_over_request_order_and_a_non_finite_logit_fails_the_body() {
        let questions = "{\"c\":{\"type\":\"choice\",\"criteria\":{\"zeta\":1,\"alpha\":2}}}";
        // encoding order alpha, zeta: alpha's logit 1.0 beats zeta's 0.0
        // though zeta comes first in the request
        let text = reply(questions, &[0x3f80, 0x0000], false).unwrap();
        assert!(text.contains("\"choice\":\"alpha\",\"confidence\":0.7311,\"probabilities\":{\"zeta\":0.2689,\"alpha\":0.7311}"));
        assert_eq!(reply(questions, &[0x7fc0, 0x0000], false), Err(Error::NonFinite));
    }
}
