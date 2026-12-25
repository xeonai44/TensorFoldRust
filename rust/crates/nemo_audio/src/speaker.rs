//! The speaker branch's streaming state between windows (speaker cache and
//! queue, arXiv 2507.18446), on the host.
//!
//! Port of `zig/src/families/nemo_audio/speaker.zig` (353 lines). The Zig
//! allocator arguments become owned `Vec`s; every floating-point operation
//! keeps upstream's f64 order.

use crate::config::Config;

/// A cache row: a row of the call's sequence, or the learnable silence row.
///
/// Upstream: `speaker.zig:7  pub const Pick`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    Row(u32),
    Sil,
}

/// The cache and queue a call starts with: rows [0, cache) of its sequence,
/// then [cache, cache + fifo).
///
/// Upstream: `speaker.zig:10  pub const State`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct State {
    pub cache: usize,
    pub fifo: usize,
    /// cache rows that are the silence row (their predictions read as 0)
    pub sil: [bool; Config::CACHE_ROWS],
}

impl Default for State {
    fn default() -> Self {
        State {
            cache: 0,
            fifo: 0,
            sil: [false; Config::CACHE_ROWS],
        }
    }
}

/// The next call's cache and queue, as rows of this call's sequence.
///
/// Upstream: `speaker.zig:17  pub const Next`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Next {
    pub cache: [Pick; Config::CACHE_ROWS],
    pub cache_len: usize,
    pub fifo: [u32; Config::FIFO_ROWS],
    pub fifo_len: usize,
}

impl Default for Next {
    fn default() -> Self {
        Next {
            cache: [Pick::Sil; Config::CACHE_ROWS],
            cache_len: 0,
            fifo: [0; Config::FIFO_ROWS],
            fifo_len: 0,
        }
    }
}

/// The state after a call ([cache; fifo; window], preds `p`, window rows
/// [lo, hi)): queue, overflow, compressed cache.
///
/// Upstream: `speaker.zig:25  pub fn update`.
pub fn update(c: &Config, st: &mut State, p: &[f32], lo: usize, hi: usize) -> Next {
    let k = c.speakers;
    let base = st.cache + st.fifo;
    let mut queue: Vec<u32> = Vec::new();
    for r in st.cache..base {
        queue.push(r as u32);
    }
    for r in base + lo..base + hi {
        queue.push(r as u32);
    }
    let popped = queue.len().saturating_sub(Config::FIFO_ROWS);
    let mut next = Next::default();
    for (i, &r) in queue[popped..].iter().enumerate() {
        next.fifo[i] = r;
    }
    next.fifo_len = queue.len() - popped;
    // the candidates: the old cache (silence rows predict 0), then what the
    // queue let go (`speaker.zig:36`)
    let n = st.cache + popped;
    let mut rows: Vec<Pick> = Vec::with_capacity(n);
    let mut preds: Vec<f64> = vec![0.0; n * k];
    for i in 0..n {
        let r: u32 = if i < st.cache {
            i as u32
        } else {
            queue[i - st.cache]
        };
        let sil = i < st.cache && st.sil[i];
        rows.push(if sil { Pick::Sil } else { Pick::Row(r) });
        for s in 0..k {
            preds[i * k + s] = if sil {
                0.0
            } else {
                f64::from(p[r as usize * k + s])
            };
        }
    }
    if n <= Config::CACHE_ROWS {
        next.cache[..n].copy_from_slice(&rows);
        next.cache_len = n;
    } else {
        let chosen = compress(c, &preds, n, st.cache.max(Config::CACHE_ROWS));
        next.cache_len = chosen.len();
        for (i, x) in chosen.into_iter().enumerate() {
            next.cache[i] = match x {
                Some(t) => rows[t],
                None => Pick::Sil,
            };
        }
    }
    st.cache = next.cache_len;
    st.fifo = next.fifo_len;
    for (i, x) in next.cache[..next.cache_len].iter().enumerate() {
        st.sil[i] = *x == Pick::Sil;
    }
    next
}

/// The cache's rows from `n` candidates, speaker by speaker in time order
/// (None: silence); `new_from` on are new.
///
/// Upstream: `speaker.zig:64  pub fn compress`.
pub fn compress(c: &Config, preds: &[f64], n: usize, new_from: usize) -> Vec<Option<usize>> {
    let k = c.speakers;
    let sil = c.sil_per_speaker;
    let col = n + sil; // a speaker's scores, its silence slots last
    let mut score = vec![0.0f64; k * col];
    // speaker s's frame score: log max(p_s, score_clamp) + the others'
    // log(1 - p_j); none while p_s < 0.5 (`speaker.zig:70`)
    for t in 0..n {
        let mut rest: f64 = 0.0;
        for s in 0..k {
            rest += clip(1.0 - preds[t * k + s]).ln();
        }
        for s in 0..k {
            let ps = preds[t * k + s];
            score[s * col + t] = if ps < f64::from(Config::SPEECH) {
                f64::NEG_INFINITY
            } else {
                clip(ps.max(f64::from(c.score_clamp))).ln() + (rest - clip(1.0 - ps).ln())
            };
        }
    }
    // per: a speaker's whole share after the silence rows; floor(per x
    // min_pos_rate) scores over log 0.5 drop the rest (`speaker.zig:79`)
    let per: f64 = ((Config::CACHE_ROWS - k * sil) / k) as f64;
    let need = (per * f64::from(c.min_pos_rate)).floor();
    let pos = 0.5f64.ln();
    for s in 0..k {
        let v = &mut score[s * col..][..n];
        let mut count: f64 = 0.0;
        for &x in v.iter() {
            count += f64::from(x > pos);
        }
        if count >= need {
            for x in v.iter_mut() {
                if x.is_nan() || *x <= pos {
                    *x = f64::NEG_INFINITY;
                }
            }
        }
    }
    // frames new to the cache: a small boost (`speaker.zig:91`)
    for s in 0..k {
        for t in new_from.min(n)..n {
            score[s * col + t] += f64::from(c.boost_latest);
        }
    }
    // each speaker's best frames boosted twice, then a wider set once, so
    // every speaker keeps some (`speaker.zig:95`)
    let mut order = vec![0usize; n];
    let half = -0.5f64.ln();
    for (rate, boost) in [
        (f64::from(c.strong_rate), 2.0 * half),
        (f64::from(c.weak_rate), half),
    ] {
        let top = (per * rate).floor() as usize;
        for s in 0..k {
            let v = &mut score[s * col..][..n];
            rank(&mut order, v);
            for &t in &order[..top.min(n)] {
                if v[t].is_finite() {
                    v[t] += boost;
                }
            }
        }
    }
    for s in 0..k {
        for j in 0..sil {
            score[s * col + n + j] = f64::INFINITY;
        }
    }
    let mut flat = vec![0usize; k * col];
    rank(&mut flat, &score);
    let mut keep = flat[..Config::CACHE_ROWS].to_vec();
    keep.sort_unstable();
    // in index order, then the picks that could not score (fewer than the
    // cache's rows did): silence rows at the end (`speaker.zig:117`)
    let mut out = vec![None; keep.len()];
    let mut o: usize = 0;
    for i in keep {
        let t = i % col;
        if score[i] == f64::NEG_INFINITY {
            continue;
        }
        out[o] = if t < n && score[i].is_finite() {
            Some(t)
        } else {
            None
        };
        o += 1;
    }
    out
}

/// Upstream: `speaker.zig:130  fn clip`.
fn clip(x: f64) -> f64 {
    x.clamp(1e-30, 1.0)
}

/// order = the indices of v from highest to lowest, ties in index order.
///
/// Upstream: `speaker.zig:135  fn rank`.
fn rank(order: &mut [usize], v: &[f64]) {
    for (o, i) in order.iter_mut().zip(0..) {
        *o = i;
    }
    order.sort_by(|&x, &y| {
        if v[x] > v[y] {
            std::cmp::Ordering::Less
        } else if v[x] < v[y] {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Stack;

    fn test_config() -> Config {
        let stack = Stack {
            width: 512,
            heads: 8,
            layers: 1,
            ffn: 1,
            rot: 64,
            qk_norm: false,
            base: 10_000.0,
        };
        Config {
            asr: stack,
            spk: stack,
            speakers: 8,
            head_width: 192,
            output: 1,
            threshold: 0.5,
            kernel_scale: 1.0,
            boost_latest: 0.05,
            score_clamp: 0.25,
            min_pos_rate: 0.5,
            strong_rate: 0.75,
            weak_rate: 1.5,
            sil_per_speaker: 1,
        }
    }

    /// Mirrors `speaker.zig:151` "nemo audio speaker state: the first window
    /// fills the queue, its overflow joins the cache".
    #[test]
    fn nemo_audio_speaker_state_the_first_window_fills_the_queue_its_overflow_joins_the_cache() {
        let c = test_config();
        let mut st = State::default();
        let p = vec![0f32; 60 * 8];
        let next = update(&c, &mut st, &p, 0, 60);
        assert_eq!(20usize, next.cache_len);
        assert_eq!(40usize, next.fifo_len);
        assert_eq!(Pick::Row(19), next.cache[19]);
        assert_eq!(20u32, next.fifo[0]);
        assert_eq!(59u32, next.fifo[39]);
    }

    /// Mirrors `speaker.zig:166` "nemo audio speaker state: a short window pops
    /// nothing from a queue with room".
    #[test]
    fn nemo_audio_speaker_state_a_short_window_pops_nothing_from_a_queue_with_room() {
        let c = test_config();
        let mut st = State::default();
        let p = [0f32; 30 * 8];
        let next = update(&c, &mut st, &p, 0, 30);
        assert_eq!(0usize, next.cache_len);
        assert_eq!(30usize, next.fifo_len);
    }

    /// Mirrors `speaker.zig:176` "nemo audio speaker cache: one active speaker
    /// keeps its best frames, silence rows fill the other speakers".
    #[test]
    fn nemo_audio_speaker_cache_one_active_speaker_keeps_its_best_frames_silence_rows_fill_the_other_speakers()
     {
        let c = test_config();
        let n = 300;
        let mut preds = vec![1e-6f64; n * 8];
        // speaker 0 active on frames 100..299, most sure on the later ones
        for t in 100..n {
            preds[t * 8] = 0.5 + 0.4 * (t - 100) as f64 / 200.0;
        }
        let out = compress(&c, &preds, n, 188);
        assert_eq!(188usize, out.len());
        let mut frames: usize = 0;
        let mut last: usize = 0;
        for x in &out {
            if let Some(t) = *x {
                assert!(t >= 100 && (frames == 0 || t > last));
                last = t;
                frames += 1;
            }
        }
        // 180 of speaker 0's frames: 188 less every speaker's silence row
        assert_eq!(180usize, frames);
        assert!(out[180].is_none());
    }

    /// brief_spk_1's first window (fp32), 460 rows: f32 [460][3], p of A, B,
    /// and 1 - prod(1 - p) of speakers 2-7 (< 0.02) (`speaker.zig:201`).
    const BRIEF: &[u8] = include_bytes!("../testdata/brief_spk_1_w0.f32");

    fn brief_cache(rate: f32, clamp: f32) -> Next {
        brief_cache_sil(rate, clamp, 1)
    }

    fn brief_cache_sil(rate: f32, clamp: f32, sil: usize) -> Next {
        let mut c = test_config();
        c.sil_per_speaker = sil;
        c.min_pos_rate = rate;
        c.score_clamp = clamp;
        let mut p = [0f32; 500 * 8];
        for t in 0..460 {
            for s in 0..3 {
                let at = (t * 3 + s) * 4;
                p[t * 8 + s] = f32::from_le_bytes(BRIEF[at..at + 4].try_into().expect("four"));
            }
        }
        let mut st = State::default();
        update(&c, &mut st, &p, 0, 500)
    }

    /// The cache: speaker A's rows, its silence row, speaker B's rows, then the
    /// other six speakers' silence rows (`speaker.zig:222`).
    fn expect_cache(next: &Next, a_rows: &[[u32; 2]], b_rows: &[[u32; 2]]) {
        expect_cache_sil(next, a_rows, b_rows, 1);
    }

    /// The same with `sil` silence rows a speaker (`speaker.zig:227`).
    fn expect_cache_sil(next: &Next, a_rows: &[[u32; 2]], b_rows: &[[u32; 2]], sil: usize) {
        let mut want = [Pick::Sil; Config::CACHE_ROWS];
        let mut i: usize = 0;
        for r in a_rows {
            for t in r[0]..r[1] {
                want[i] = Pick::Row(t);
                i += 1;
            }
        }
        i += sil;
        for r in b_rows {
            for t in r[0]..r[1] {
                want[i] = Pick::Row(t);
                i += 1;
            }
        }
        assert_eq!(Config::CACHE_ROWS, next.cache_len);
        for (w, x) in want.iter().zip(&next.cache[..next.cache_len]) {
            assert_eq!(*w, *x);
        }
    }

    const BRIEF_A: [[u32; 2]; 13] = [
        [188, 211],
        [213, 224],
        [225, 228],
        [241, 243],
        [245, 247],
        [290, 292],
        [296, 298],
        [299, 309],
        [317, 327],
        [333, 355],
        [366, 375],
        [385, 417],
        [424, 460],
    ];

    /// Mirrors `speaker.zig:245` "nemo audio speaker cache: a brief speaker with
    /// few positive scores keeps its 16 boosted rows (rate 0.5 and 1.0)".
    #[test]
    fn nemo_audio_speaker_cache_a_brief_speaker_with_few_positive_scores_keeps_its_16_boosted_rows_rate_0_5_and_1_0()
     {
        let b = [[260u32, 270], [271, 277]];
        expect_cache(&brief_cache(0.5, 0.25), &BRIEF_A, &b);
        expect_cache(&brief_cache(1.0, 0.25), &BRIEF_A, &b);
    }

    /// Mirrors `speaker.zig:251` "nemo audio speaker cache: rate 0 keeps only a
    /// brief speaker's positive scores, A's rows take the rest".
    #[test]
    fn nemo_audio_speaker_cache_rate_0_keeps_only_a_brief_speakers_positive_scores_as_rows_take_the_rest()
     {
        let a = [
            [188u32, 230],
            [233, 235],
            [240, 247],
            [290, 292],
            [296, 309],
            [317, 327],
            [333, 355],
            [366, 375],
            [384, 417],
            [424, 460],
        ];
        let b = [[260u32, 261], [267, 268], [275, 277]];
        expect_cache(&brief_cache(0.0, 0.25), &a, &b);
    }

    /// Mirrors `speaker.zig:257` "nemo audio speaker cache: frames under p = 0.5
    /// never score".
    #[test]
    fn nemo_audio_speaker_cache_frames_under_p_0_5_never_score() {
        let c = test_config();
        let n = 300;
        let mut preds = [1e-6f64; 300 * 8];
        for t in 0..n {
            preds[t * 8] = 0.99;
        }
        // speaker 1 at 0.3-0.49 on 40 frames where speaker 0 drops to 0.2:
        // boosted, they would beat speaker 0's frames
        for t in 100..140 {
            preds[t * 8] = 0.2;
            preds[t * 8 + 1] = 0.3 + 0.19 * (t - 100) as f64 / 40.0;
        }
        let out = compress(&c, &preds, n, 188);
        // speaker 0's 180 frames, then eight silence rows
        for x in &out[0..180] {
            assert!(x.is_some_and(|t| !(100..140).contains(&t)));
        }
        for x in &out[180..] {
            assert!(x.is_none());
        }
    }

    /// Mirrors `speaker.zig:275` "nemo audio speaker cache: a clamp of 0.6 ranks
    /// a brief speaker's frames under 0.6 by the other speakers alone".
    #[test]
    fn nemo_audio_speaker_cache_a_clamp_of_0_6_ranks_a_brief_speakers_frames_under_0_6_by_the_other_speakers_alone()
     {
        // NeMo's cache for this window with pred_score_threshold 0.6: B's row
        // 273 (p 0.598, A 0.176) gives way to 270
        let b = [[260u32, 273], [274, 277]];
        expect_cache(&brief_cache(0.5, 0.6), &BRIEF_A, &b);
    }

    /// Mirrors `speaker.zig:281` "nemo audio speaker cache: the rule needs
    /// floor(22 x min_pos_rate) positive scores".
    #[test]
    fn nemo_audio_speaker_cache_the_rule_needs_floor_22_x_min_pos_rate_positive_scores() {
        let mut c = test_config();
        let n = 400;
        let mut preds = [1e-6f64; 400 * 8];
        for t in 0..n {
            preds[t * 8] = 0.99;
        }
        // speaker 1: 11 positive frames (0.62 against 0.1) and 5 more just
        // over 0.5
        for t in 100..116 {
            preds[t * 8] = 0.1;
            preds[t * 8 + 1] = if t < 111 { 0.62 } else { 0.52 };
        }
        for (rate, want) in [(0.54f32, 11usize), (0.55, 16)] {
            c.min_pos_rate = rate;
            let out = compress(&c, &preds, n, 188);
            let mut kept: usize = 0;
            for x in &out {
                kept += usize::from(x.is_some_and(|t| (100..116).contains(&t)));
            }
            assert_eq!(want, kept);
        }
    }

    /// gap37 (brief_spk_1's first 8 s, 37 s of zeros, the rest), window 0
    /// (fp32): f32 [460], A's p (others < 0.001) (`speaker.zig:303`).
    const GAP: &[u8] = include_bytes!("../testdata/gap37_w0.f32");

    /// Mirrors `speaker.zig:305` "nemo audio speaker cache: with only 92 frames
    /// over p = 0.5, the rest of the cache is silence rows at its end".
    #[test]
    fn nemo_audio_speaker_cache_with_only_92_frames_over_p_0_5_the_rest_of_the_cache_is_silence_rows_at_its_end()
     {
        let mut c = test_config();
        let mut p = [0f32; 500 * 8];
        for t in 0..460 {
            let at = t * 4;
            p[t * 8] = f32::from_le_bytes(GAP[at..at + 4].try_into().expect("four"));
        }
        // NeMo's cache after this window, with pred_score_threshold 0.25 and
        // 0.1 alike
        for clamp in [0.25f32, 0.1] {
            c.score_clamp = clamp;
            let mut st = State::default();
            let next = update(&c, &mut st, &p, 0, 500);
            assert_eq!(Config::CACHE_ROWS, next.cache_len);
            let mut i: usize = 0;
            for r in [[6u32, 30], [32, 100]] {
                for t in r[0]..r[1] {
                    assert_eq!(Pick::Row(t), next.cache[i]);
                    i += 1;
                }
            }
            for x in &next.cache[i..next.cache_len] {
                assert_eq!(&Pick::Sil, x);
            }
        }
    }

    /// Mirrors `speaker.zig:325` "nemo audio speaker cache: two silence rows a
    /// speaker share floor((188 - 16) / 8) = 21 rows each".
    #[test]
    fn nemo_audio_speaker_cache_two_silence_rows_a_speaker_share_floor_188_minus_16_div_8_21_rows_each()
     {
        let mut c = test_config();
        c.sil_per_speaker = 2;
        let n = 400;
        let mut preds = [1e-6f64; 400 * 8];
        for t in 0..n {
            preds[t * 8] = 0.99;
        }
        // speaker 1: 11 positive frames and 5 more just over 0.5;
        // floor(21 x 0.565) = 11 fires, 21.5 or 22 would need 12
        for t in 100..116 {
            preds[t * 8] = 0.1;
            preds[t * 8 + 1] = if t < 111 { 0.62 } else { 0.52 };
        }
        c.min_pos_rate = 0.565;
        let out = compress(&c, &preds, n, 188);
        // A's frames, its two silence rows (161-162), B's 11, then 14 silence
        // rows (174-187), as in NeMo's sil-2 cache
        let a_rows = Config::CACHE_ROWS - 2 - 11 - 14;
        for x in &out[0..a_rows] {
            assert!(x.is_some_and(|t| !(100..116).contains(&t)));
        }
        for x in &out[a_rows..][..2] {
            assert!(x.is_none());
        }
        for (x, t) in out[a_rows + 2..][..11].iter().zip(100..111) {
            assert_eq!(&Some(t), x);
        }
        for x in &out[a_rows + 13..] {
            assert!(x.is_none());
        }
    }

    /// Mirrors `speaker.zig:348` "nemo audio speaker cache: with two silence
    /// rows, a brief speaker's boosts count from the share 21 (15 rows, not
    /// 16)".
    #[test]
    fn nemo_audio_speaker_cache_with_two_silence_rows_a_brief_speakers_boosts_count_from_the_share_21_15_rows_not_16()
     {
        // NeMo's fp32 sil-2 cache, window 0: B's 4 positives don't fire the
        // rule, so it keeps floor(21 x 0.75) = 15 rows
        let a = [
            [188u32, 211],
            [214, 218],
            [220, 224],
            [226, 228],
            [242, 243],
            [245, 247],
            [290, 291],
            [296, 298],
            [299, 308],
            [317, 327],
            [333, 355],
            [366, 375],
            [385, 417],
            [424, 460],
        ];
        let b = [[260u32, 270], [272, 277]];
        expect_cache_sil(&brief_cache_sil(0.5, 0.25, 2), &a, &b, 2);
    }
}
