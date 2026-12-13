//! A request's prompt rows in the training layout:
//! [reference prefix | speaker row] [condition rows] text `[silence]`.
//!
//! Port of `zig/src/families/zonos3/prompt.zig` (166 lines).

use crate::config::{AUDIO_PAD_ID, CODEBOOK_SIZE, CODEBOOKS, CONDITIONS, FRAME_WIDTH, TEXT_VOCAB};

/// The text's beginning id (prompt.zig:9).
pub const BOS: i32 = 2;
/// The text's end id (prompt.zig:10).
pub const EOS: i32 = 3;
/// SuperBPE id + 4 is the text id (prompt.zig:11).
pub const TOKEN_OFFSET: u32 = 4;

/// The voice: a 192-d embedding in the speaker row, or reference codes
/// `[frames][10]` as a delayed prefix.
///
/// Upstream: `prompt.zig:14  pub const Speaker`.
#[derive(Clone, Copy, Debug)]
pub enum Speaker<'a> {
    None,
    Embedding,
    Reference(&'a [[i32; CODEBOOKS]]),
}

/// The prompt rows and the landmarks the caller replaces.
///
/// Upstream: `prompt.zig:20  pub const Prompt`.
#[derive(Debug, PartialEq, Eq)]
pub struct Prompt {
    pub rows: Vec<[i32; FRAME_WIDTH]>,
    /// The row the speaker projection replaces.
    pub speaker_row: Option<usize>,
    /// The first of the condition rows.
    pub condition_row: usize,
    /// Silence rows at the end: decoded as left context with the generated
    /// frames.
    pub prefill: usize,
}

/// The prompt builder's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptError {
    EmptyReference,
    BadReferenceCode,
    EmptyText,
    BadTextToken,
}

impl std::fmt::Display for PromptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PromptError::EmptyReference => "EmptyReference",
            PromptError::BadReferenceCode => "BadReferenceCode",
            PromptError::EmptyText => "EmptyText",
            PromptError::BadTextToken => "BadTextToken",
        })
    }
}

impl std::error::Error for PromptError {}

fn blank() -> [i32; FRAME_WIDTH] {
    let mut r = [AUDIO_PAD_ID as i32; FRAME_WIDTH];
    r[CODEBOOKS] = TEXT_VOCAB as i32;
    r
}

/// Row `i` of `frames` code frames delayed a row a codebook: codebook j holds
/// frame i - j, padding outside.
///
/// Upstream: `prompt.zig:38  fn delayed`.
fn delayed(codes: &[[i32; CODEBOOKS]], i: usize) -> [i32; FRAME_WIDTH] {
    let mut r = blank();
    for (j, code) in r[..CODEBOOKS].iter_mut().enumerate() {
        if i >= j && i - j < codes.len() {
            *code = codes[i - j][j];
        }
    }
    r
}

/// A reference clip's codes as a prompt's first rows: delayed a row a
/// codebook, then their flushed tail.
///
/// Upstream: `prompt.zig:47  pub fn referenceRows`.
///
/// # Errors
/// [`PromptError::EmptyReference`] for no codes, and
/// [`PromptError::BadReferenceCode`] for one outside the codebook.
pub fn reference_rows(codes: &[[i32; CODEBOOKS]]) -> Result<Vec<[i32; FRAME_WIDTH]>, PromptError> {
    if codes.is_empty() {
        return Err(PromptError::EmptyReference);
    }
    for row in codes {
        for &code in row {
            if code < 0 || code >= CODEBOOK_SIZE as i32 {
                return Err(PromptError::BadReferenceCode);
            }
        }
    }
    Ok((0..codes.len() + CODEBOOKS - 1)
        .map(|i| delayed(codes, i))
        .collect())
}

/// `ids`: the text's SuperBPE ids. `silence`: the codec's silence frame,
/// `silence_frames` of it prefilled (0: none).
///
/// Upstream: `prompt.zig:56  pub fn build`.
///
/// # Errors
/// [`PromptError::EmptyText`] for no ids, [`PromptError::BadTextToken`] for
/// one past the text vocabulary, and the reference's refusals.
pub fn build(
    ids: &[u32],
    speaker: Speaker<'_>,
    silence: [i32; CODEBOOKS],
    silence_frames: usize,
) -> Result<Prompt, PromptError> {
    if ids.is_empty() {
        return Err(PromptError::EmptyText);
    }
    let mut rows: Vec<[i32; FRAME_WIDTH]> = Vec::new();
    let mut speaker_row = None;
    match speaker {
        Speaker::None => {}
        Speaker::Embedding => {
            speaker_row = Some(0);
            rows.push(blank());
        }
        Speaker::Reference(codes) => rows.extend(reference_rows(codes)?),
    }
    let condition_row = rows.len();
    for _ in 0..CONDITIONS {
        rows.push(blank());
    }
    let mut text = blank();
    text[CODEBOOKS] = BOS;
    rows.push(text);
    for &id in ids {
        if u64::from(id) + u64::from(TOKEN_OFFSET) >= TEXT_VOCAB as u64 {
            return Err(PromptError::BadTextToken);
        }
        text[CODEBOOKS] = (id + TOKEN_OFFSET) as i32;
        rows.push(text);
    }
    text[CODEBOOKS] = EOS;
    rows.push(text);
    // the silence frame repeated, delayed, without its flushed tail:
    // generation continues the delay pattern
    for i in 0..silence_frames {
        let mut r = blank();
        for (j, code) in r[..(i + 1).min(CODEBOOKS)].iter_mut().enumerate() {
            *code = silence[j];
        }
        rows.push(r);
    }
    Ok(Prompt {
        rows,
        speaker_row,
        condition_row,
        prefill: silence_frames,
    })
}

/// The whitespace that the collapse treats as a run: Zig's `isSpace`
/// (prompt.zig:94).
fn is_space(c: char) -> bool {
    matches!(c,
        '\u{09}'..='\u{0d}'
        | '\u{1c}'..='\u{20}'
        | '\u{85}'
        | '\u{a0}'
        | '\u{1680}'
        | '\u{2000}'..='\u{200a}'
        | '\u{2028}'
        | '\u{2029}'
        | '\u{202f}'
        | '\u{205f}'
        | '\u{3000}')
}

/// A run of whitespace that holds anything but plain spaces becomes one space.
///
/// Upstream: `prompt.zig:102  pub fn collapseLineBreaks`.
pub fn collapse_line_breaks(text: &str) -> String {
    let mut out = String::new();
    let mut run_start: Option<usize> = None;
    let mut run_break = false;
    for (at, c) in text.char_indices() {
        if is_space(c) {
            if run_start.is_none() {
                run_start = Some(at);
            }
            run_break = run_break || c != ' ';
            continue;
        }
        if let Some(s) = run_start {
            out.push_str(if run_break { " " } else { &text[s..at] });
            run_start = None;
            run_break = false;
        }
        out.push(c);
    }
    if let Some(s) = run_start {
        out.push_str(if run_break { " " } else { &text[s..] });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors prompt.zig:128: an embedding voice gives the speaker row, three
    /// condition rows, the text and the silence rows.
    #[test]
    fn an_embedding_voice_lays_out_speaker_conditions_text_and_silence() {
        let silence = [1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337];
        let p = build(&[1138, 7], Speaker::Embedding, silence, 3).expect("a voice and text");
        assert_eq!(p.rows.len(), 1 + 3 + 4 + 3);
        assert_eq!(p.speaker_row, Some(0));
        assert_eq!(p.condition_row, 1);
        assert_eq!(p.rows[4][CODEBOOKS], BOS);
        assert_eq!(p.rows[5][CODEBOOKS], 1142);
        assert_eq!(p.rows[7][CODEBOOKS], EOS);
        assert_eq!(
            p.rows[8][..3],
            [1918, AUDIO_PAD_ID as i32, AUDIO_PAD_ID as i32]
        );
        assert_eq!(p.rows[10][..4], [1918, 746, 3544, AUDIO_PAD_ID as i32]);
        assert_eq!(p.rows[10][CODEBOOKS], TEXT_VOCAB as i32);
    }

    /// Mirrors prompt.zig:144: reference codes are delayed a row a codebook and
    /// flushed with padding.
    #[test]
    fn reference_codes_are_delayed_and_flushed_with_padding() {
        let mut codes = [[0i32; CODEBOOKS]; 2];
        for (f, row) in codes.iter_mut().enumerate() {
            for (j, code) in row.iter_mut().enumerate() {
                *code = (100 * (f + 1) + j) as i32;
            }
        }
        let p = build(&[5], Speaker::Reference(&codes), [0; CODEBOOKS], 0)
            .expect("reference rows and text");
        assert_eq!(p.rows.len(), 2 + CODEBOOKS - 1 + 3 + 3);
        assert_eq!(p.speaker_row, None);
        assert_eq!(p.condition_row, 11);
        assert_eq!(p.rows[0][..2], [100, AUDIO_PAD_ID as i32]);
        assert_eq!(p.rows[1][..3], [200, 101, AUDIO_PAD_ID as i32]);
        assert_eq!(p.rows[2][..3], [AUDIO_PAD_ID as i32, 201, 102]);
        assert_eq!(p.rows[10][9], 209);
    }

    /// Mirrors prompt.zig:161: breaks become a space, runs of plain spaces stay.
    #[test]
    fn collapse_line_breaks_leaves_plain_space_runs() {
        let got = collapse_line_breaks("one  two\n\nthree \t four\n");
        assert_eq!(got, "one  two three four ");
    }
}
