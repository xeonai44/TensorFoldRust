//! Kept states in device buffers on disk (`--learn-conversations`): one
//! image, its copies, probe and identity facts.
//!
//! Port of `zig/src/native/cuda_kept.zig` (203 lines): the generic
//! [`KeptView`] image over a family's words and two buffers, the copy path's
//! range walk and drain-on-error, and the prompt/drafter key extension. The
//! live CUDA stream/memcpy bindings become the [`CopyChunk`] port, so the
//! host rules run over safe mock buffers; the probe's backend pass stays in
//! the CUDA runtime layer.

use std::path::Path;

use tensorfold_core::disk_identity;
use tensorfold_core::persistence_policy;
use tensorfold_core::rows_image::{Part, Range};
use tensorfold_core::wyhash::Wyhash;

/// The words of a state that holds nothing but its position (and its family's Words otherwise).
///
/// Upstream: `cuda_kept.zig:12  const Position`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Position {
    pub at: u64,
    pub pad: u64,
}

/// Why a kept state's image operation was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    KeptWordsDiffer,
    BadKeptRange,
    NotReady,
    PromptHash(String),
}

impl Error {
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Error::KeptWordsDiffer => "KeptWordsDiffer",
            Error::BadKeptRange => "BadKeptRange",
            Error::NotReady => "NotReady",
            Error::PromptHash(_) => "PromptHash",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::PromptHash(e) => write!(f, "prompt hash failed: {e}"),
            other => f.write_str(other.name()),
        }
    }
}

impl std::error::Error for Error {}

/// The family's view of a kept state: its target, state type, buffers, words,
/// parts and facts (upstream's `Kept(V)`).
///
/// Upstream: `cuda_kept.zig:20  pub fn Kept(comptime V: type) type`.
pub trait KeptView {
    type Target;
    type State;
    type Words: Copy;

    /// Bytes of the state's words (`@sizeOf(Words)`; default `Position` = 16).
    const WORDS_BYTES: usize = 16;
    /// A family that splits over ranks keeps one rank's states: `--tp` refuses `--learn-conversations`.
    const ONE_RANK: bool = false;
    /// The seed the identity probe hashes with.
    const PROBE_SEED: u64 = 0;

    /// The family's parts after the words.
    fn parts(target: &Self::Target, at: u32, out: &mut Vec<Part>);

    /// The lengths of the family's two device buffers.
    fn buffer_lens(state: &Self::State) -> [usize; 2];

    /// The state's words.
    fn words_of(state: &Self::State) -> Self::Words;

    /// Serialize the words little-endian.
    fn words_to_bytes(words: &Self::Words, out: &mut [u8]);

    /// Deserialize the words.
    fn words_from_bytes(bytes: &[u8]) -> Self::Words;

    /// Write the words back; the default refuses a state that stood elsewhere
    /// (`if w.at != st.at return error.KeptWordsDiffer`).
    ///
    /// # Errors
    /// [`Error::KeptWordsDiffer`] when the words move the state.
    fn set_words(state: &mut Self::State, words: Self::Words) -> Result<(), Error>;
}

/// The image's parts: the words, then the family's.
///
/// Upstream: `cuda_kept.zig:49  fn parts`.
pub fn parts<V: KeptView>(target: &V::Target, at: u32, out: &mut Vec<Part>) {
    out.push(Part {
        bytes: V::WORDS_BYTES as u64,
        ..Part::default()
    });
    V::parts(target, at, out);
}

/// One copy chunk handed to the device port.
pub enum CopyChunk<'a> {
    Out {
        which: usize,
        offset: usize,
        dst: &'a mut [u8],
    },
    In {
        which: usize,
        offset: usize,
        src: &'a [u8],
    },
}

/// Why the device port refused a copy or a drain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyFailure {
    NotReady,
}


/// The probe's fixed prompt tokens: 4,096 + 40 + 7 rows.
///
/// Upstream: `cuda_kept.zig:115  var toks: [4096 + 40 + 7]u32`.
pub const PROBE_TOKENS: usize = 4096 + 40 + 7;

/// The rows a family's identity probe runs: its served window's half when it
/// declares a context, else the whole fixed prompt.
///
/// Upstream: `cuda_kept.zig:119  const count`.
#[must_use]
pub fn probe_count(context: Option<usize>) -> usize {
    match context {
        Some(c) => PROBE_TOKENS.min(c / 2),
        None => PROBE_TOKENS,
    }
}

/// The probe's marked row: seven rows before the pass's end; `None` when the
/// window has under 8 rows (nothing to keep or hash, the family's seed stays).
///
/// Upstream: `cuda_kept.zig:121  if (count < 8) ...` and `const marks`.
#[must_use]
pub fn probe_mark(count: usize) -> Option<u32> {
    (count >= 8).then(|| (count - 7) as u32)
}

/// Copy `ranges` between `host` and `state`'s image (`out`: gather to host,
/// otherwise scatter from host). A failure part way drains the queued copies;
/// a scatter writes the words back after the copies complete.
///
/// Upstream: `cuda_kept.zig:53  fn copy`.
///
/// # Errors
/// [`Error::BadKeptRange`] for a range past the image, [`Error::NotReady`] for
/// a refused copy or drain, and [`Error::KeptWordsDiffer`] from `set_words`.
pub fn copy_ranges<V: KeptView>(
    state: &mut V::State,
    ranges: &[Range],
    host: &mut [u8],
    out: bool,
    mut port: impl FnMut(CopyChunk<'_>) -> Result<(), CopyFailure>,
    mut synchronize: impl FnMut() -> Result<(), CopyFailure>,
    mut drain: impl FnMut(),
) -> Result<(), Error> {
    let result = (|| -> Result<(), Error> {
        let lens = V::buffer_lens(state);
        let held = lens[0] + lens[1];
        let mut wbuf = vec![0u8; V::WORDS_BYTES];
        let mut words = V::words_of(state);
        V::words_to_bytes(&words, &mut wbuf);
        let words_bytes = V::WORDS_BYTES;
        let mut o: usize = 0;
        for g in ranges {
            let mut off = g.off as usize;
            let mut len = g.len as usize;
            if off.saturating_add(len) > words_bytes + held {
                return Err(Error::BadKeptRange);
            }
            if off < words_bytes {
                let n = len.min(words_bytes - off);
                if out {
                    host[o..o + n].copy_from_slice(&wbuf[off..off + n]);
                } else {
                    wbuf[off..off + n].copy_from_slice(&host[o..o + n]);
                }
                o += n;
                off += n;
                len -= n;
            }
            while len > 0 {
                let in_img = off - words_bytes;
                let which = usize::from(in_img >= lens[0]);
                let at = if which == 0 { in_img } else { in_img - lens[0] };
                let n = len.min(lens[which] - at);
                if out {
                    port(CopyChunk::Out {
                        which,
                        offset: at,
                        dst: &mut host[o..o + n],
                    })
                    .map_err(|_| Error::NotReady)?;
                } else {
                    port(CopyChunk::In {
                        which,
                        offset: at,
                        src: &host[o..o + n],
                    })
                    .map_err(|_| Error::NotReady)?;
                }
                o += n;
                off += n;
                len -= n;
            }
        }
        synchronize().map_err(|_| Error::NotReady)?;
        if !out {
            words = V::words_from_bytes(&wbuf);
            V::set_words(state, words)?;
        }
        Ok(())
    })();
    if result.is_err() {
        drain();
    }
    result
}

/// The tokenizer's and template's bytes, then the drafter's checkpoint: what
/// a family's image cannot show.
///
/// Upstream: `cuda_kept.zig:15  pub fn promptHash`.
///
/// # Errors
/// An unreadable prompt or drafter checkpoint file.
pub fn prompt_hash(dir: &Path, drafter: Option<&Path>) -> Result<u64, Error> {
    let mut h = Wyhash::init(0x6b70);
    disk_identity::prompt_files(&mut h, dir)
        .map_err(|e| Error::PromptHash(format!("{e}")))?;
    if let Some(d) = drafter {
        disk_identity::checkpoint(&mut h, d)
            .map_err(|e| Error::PromptHash(format!("{e}")))?;
    }
    Ok(h.final_())
}

/// `id` extended with `prompt_hash`: what the prompt's tokens came from, which
/// the image cannot show.
///
/// Upstream: `cuda_kept.zig:197  pub fn prompted`.
///
/// # Errors
/// An unreadable prompt or drafter checkpoint file.
pub fn prompted(dir: &Path, drafter: Option<&Path>, id: u64) -> Result<u64, Error> {
    let ph = [prompt_hash(dir, drafter)?];
    Ok(persistence_policy::extend(id, "kept-prompt-v1", &ph))
}

/// [`prompt_hash`] and [`prompted`] for an open-options pair, kept as a
/// convenience for the host layer.
pub fn prompted_for(
    dir: &Path,
    drafter: Option<&str>,
    id: u64,
) -> Result<u64, Error> {
    prompted(dir, drafter.map(Path::new), id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone)]
    struct View;
    #[derive(Clone)]
    struct State {
        at: u32,
        one: Rc<RefCell<Vec<u8>>>,
        two: Option<Rc<RefCell<Vec<u8>>>>,
    }
    impl KeptView for View {
        type Target = ();
        type State = State;
        type Words = Position;
        const PROBE_SEED: u64 = 1;

        fn parts(_t: &(), at: u32, out: &mut Vec<Part>) {
            out.push(Part { bytes: at as u64 * 8, row: 8, ..Part::default() });
            out.push(Part { bytes: 32, ..Part::default() });
        }
        fn buffer_lens(st: &State) -> [usize; 2] {
            [
                st.one.borrow().len(),
                st.two.as_ref().map_or(0, |b| b.borrow().len()),
            ]
        }
        fn words_of(st: &State) -> Position {
            Position { at: st.at as u64, pad: 0 }
        }
        fn words_to_bytes(w: &Position, out: &mut [u8]) {
            out[..8].copy_from_slice(&w.at.to_le_bytes());
            out[8..16].copy_from_slice(&w.pad.to_le_bytes());
        }
        fn words_from_bytes(bytes: &[u8]) -> Position {
            let at = u64::from_le_bytes(bytes[..8].try_into().unwrap());
            let pad = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
            Position { at, pad }
        }
        fn set_words(st: &mut State, w: Position) -> Result<(), Error> {
            if w.at != st.at as u64 {
                return Err(Error::KeptWordsDiffer);
            }
            Ok(())
        }
    }

    struct HostPort {
        one: Rc<RefCell<Vec<u8>>>,
        two: Option<Rc<RefCell<Vec<u8>>>>,
        allowed: usize,
        copies: usize,
        pending: usize,
    }

    impl HostPort {
        fn queue(&mut self) -> bool {
            if self.copies == self.allowed {
                return false;
            }
            self.copies += 1;
            self.pending += 1;
            true
        }
        fn port(&mut self, chunk: CopyChunk<'_>) -> Result<(), CopyFailure> {
            if !self.queue() {
                return Err(CopyFailure::NotReady);
            }
            match chunk {
                CopyChunk::Out { which, offset, dst } => {
                    let b = if which == 0 { &self.one } else { self.two.as_ref().unwrap() };
                    let b = b.borrow();
                    dst.copy_from_slice(&b[offset..offset + dst.len()]);
                }
                CopyChunk::In { which, offset, src } => {
                    let b = if which == 0 { &self.one } else { self.two.as_ref().unwrap() };
                    let mut b = b.borrow_mut();
                    b[offset..offset + src.len()].copy_from_slice(src);
                }
            }
            Ok(())
        }
    }

    fn state(at: u32, one: Vec<u8>, two: Option<Vec<u8>>) -> State {
        State {
            at,
            one: Rc::new(RefCell::new(one)),
            two: two.map(|b| Rc::new(RefCell::new(b))),
        }
    }

    fn port_for(st: &State, allowed: usize) -> HostPort {
        HostPort {
            one: Rc::clone(&st.one),
            two: st.two.clone(),
            allowed,
            copies: 0,
            pending: 0,
        }
    }

    /// Mirrors `cuda_kept_test.zig` "CUDA kept: an image's ranges cross the words and both buffers, and read back equal".
    #[test]
    fn cuda_kept_an_images_ranges_cross_the_words_and_both_buffers_and_read_back_equal() {
        let a: Vec<u8> = (0..32).map(|i| i as u8).collect();
        let b: Vec<u8> = (0..32).map(|i| 100 + i as u8).collect();
        let st = state(4, a.clone(), Some(b.clone()));
        let mut host = vec![0u8; 16 + 64];
        let all = [Range { off: 0, len: host.len() as u64 }];
        let mut port = port_for(&st, usize::MAX);
        copy_ranges::<View>(
            &mut state(4, a.clone(), Some(b.clone())),
            &all,
            &mut host,
            true,
            |c| port.port(c),
            || Ok(()),
            || {},
        )
        .expect("gather");
        assert_eq!(u64::from_le_bytes(host[0..8].try_into().unwrap()), 4);
        assert_eq!(&host[16..48], &a[..]);
        assert_eq!(&host[48..80], &b[..]);

        // scatter the split ranges back into a zeroed state
        let target_state = state(4, vec![0u8; 32], Some(vec![0u8; 32]));
        let mut port = port_for(&target_state, usize::MAX);
        let split = [
            Range { off: 40, len: 40 },
            Range { off: 0, len: 40 },
        ];
        let mut parted = vec![0u8; 80];
        parted[0..40].copy_from_slice(&host[40..80]);
        parted[40..80].copy_from_slice(&host[0..40]);
        let mut target = target_state.clone();
        copy_ranges::<View>(
            &mut target,
            &split,
            &mut parted,
            false,
            |c| port.port(c),
            || Ok(()),
            || {},
        )
        .expect("scatter");
        assert_eq!(&*target.one.borrow(), &a[..]);
        assert_eq!(&*target.two.as_ref().unwrap().borrow(), &b[..]);
    }

    /// Mirrors `cuda_kept_test.zig` "CUDA kept: a state whose words stand elsewhere is refused as a bad file".
    #[test]
    fn cuda_kept_a_state_whose_words_stand_elsewhere_is_refused_as_a_bad_file() {
        let st = state(4, vec![0u8; 32], None);
        let mut target = st.clone();
        let mut host = [0u8; 16];
        host[0] = 5;
        let mut port = port_for(&st, usize::MAX);
        let got = copy_ranges::<View>(
            &mut target,
            &[Range { off: 0, len: 16 }],
            &mut host,
            false,
            |c| port.port(c),
            || Ok(()),
            || {},
        );
        assert_eq!(got, Err(Error::KeptWordsDiffer));
    }

    /// Mirrors `cuda_kept_test.zig` "Flash Next completion: a kept state's copy out or in that fails part way drains the copies it queued".
    #[test]
    fn flash_next_completion_a_kept_states_copy_out_or_in_that_fails_part_way_drains_the_copies_it_queued() {
        for refused in [true, false] {
            for out in [true, false] {
                let st = state(0, vec![0u8; 1024], None);
                let mut target = st.clone();
                let port = Rc::new(RefCell::new(port_for(&st, 1)));
                let mut host = vec![0u8; 16 + 1024];
                let second: u64 = if refused { 512 } else { 1024 };
                let ranges = [
                    Range { off: 0, len: 16 + 512 },
                    Range { off: 16 + 512, len: second },
                ];
                let p1 = Rc::clone(&port);
                let p2 = Rc::clone(&port);
                let p3 = Rc::clone(&port);
                let got = copy_ranges::<View>(
                    &mut target,
                    &ranges,
                    &mut host,
                    out,
                    |c| p1.borrow_mut().port(c),
                    || {
                        p2.borrow_mut().pending = 0;
                        Ok(())
                    },
                    || p3.borrow_mut().pending = 0,
                );
                assert_eq!(
                    got,
                    Err(if refused { Error::NotReady } else { Error::BadKeptRange })
                );
                assert_eq!(port.borrow().copies, 1);
                assert_eq!(port.borrow().pending, 0);
            }
        }
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "tf-cuda-kept-{}-{}-{}",
            tag,
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    /// Mirrors `cuda_kept_test.zig` "CUDA kept: another tokenizer, template or drafter moves the key, a missing file does not fail".
    #[test]
    fn cuda_kept_another_tokenizer_template_or_drafter_moves_the_key_a_missing_file_does_not_fail() {
        let dir = temp_dir("hash");
        let bare = prompt_hash(&dir, None).expect("bare");
        std::fs::write(dir.join("chat_template.jinja"), "one").unwrap();
        let template = prompt_hash(&dir, None).expect("template");
        assert_ne!(bare, template);
        std::fs::write(dir.join("chat_template.jinja"), "two").unwrap();
        assert_ne!(template, prompt_hash(&dir, None).expect("changed"));
        let same = prompt_hash(&dir, None).expect("same");
        std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        assert_ne!(same, prompt_hash(&dir, None).expect("tokenizer"));
        let plain = prompt_hash(&dir, None).expect("plain");
        let draft = dir.join("draft");
        std::fs::create_dir_all(&draft).unwrap();
        std::fs::write(draft.join("config.json"), "{}").unwrap();
        let drafted = prompt_hash(&dir, Some(&draft)).expect("drafted");
        assert_ne!(plain, drafted);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Port-added: the words part leads the image and the family's parts follow;
    /// `prompted` extends a legacy key with the prompt files.
    #[test]
    fn port_added_parts_lead_with_words_and_prompted_extends_the_key() {
        let mut out = Vec::new();
        parts::<View>(&(), 4, &mut out);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].bytes, 16);
        assert_eq!(out[1].bytes, 32);
        assert_eq!(out[1].row, 8);
        let dir = temp_dir("prompted");
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        let a = prompted(&dir, None, 9).expect("a");
        assert_ne!(a, prompted(&dir, None, 10).expect("b"));
        assert_eq!(a, prompted_for(&dir, None, 9).expect("same"));
        std::fs::remove_dir_all(&dir).unwrap();
        const { assert!(!ExpectOneRank::ONE_RANK) };
    }

    /// Mirrors `cuda_kept_test.zig` "CUDA kept: a window under 16 tokens skips the identity probe, and 16 probes with a mark past row 0".
    #[test]
    fn cuda_kept_a_window_under_16_tokens_skips_the_identity_probe_and_16_probes_with_a_mark_past_row_0() {
        for window in [1usize, 8, 14, 15] {
            let count = probe_count(Some(window));
            assert_eq!(probe_mark(count), None, "window {window}");
        }
        let count = probe_count(Some(16));
        assert_eq!(count, 8);
        assert_eq!(probe_mark(count), Some(1));
        assert_eq!(probe_mark(probe_count(None)), Some((PROBE_TOKENS - 7) as u32));
    }

    struct ExpectOneRank;
    impl KeptView for ExpectOneRank {
        type Target = ();
        type State = ();
        type Words = Position;
        fn parts(_: &(), _: u32, _: &mut Vec<Part>) {}
        fn buffer_lens(_: &()) -> [usize; 2] {
            [0, 0]
        }
        fn words_of(_: &()) -> Position {
            Position::default()
        }
        fn words_to_bytes(_: &Position, out: &mut [u8]) {
            out.fill(0);
        }
        fn words_from_bytes(_: &[u8]) -> Position {
            Position::default()
        }
        fn set_words(_: &mut (), _: Position) -> Result<(), Error> {
            Ok(())
        }
    }
}
