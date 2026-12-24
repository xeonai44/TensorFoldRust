//! Image conversations stay in RAM: their states are never queued for disk,
//! and the log says so.
//!
//! Port of `zig/src/core/rows_image_note_test.zig` (53 lines).

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use crate::prompt_cache::{Rules, Store};
    use crate::rows_fake::Fake;
    use crate::rows_store::{self, Options, Spill};
    use crate::stream::Image;
    use tensorfold_core::prompt_cache_note::{Heard, SINK};

    /// Mirrors `rows_image_note_test.zig:9`.
    #[test]
    fn one_notice_a_conversation_along_its_marks_and_warm_keeps_another_prefix_gets_its_own() {
        for sync in [false, true] {
            for kind in 0..3u32 {
                let dir = std::env::temp_dir().join(format!(
                    "tf-image-note-{sync}-{kind}-{}",
                    std::process::id()
                ));
                let _ = std::fs::remove_dir_all(&dir);
                let dir_s = dir.to_string_lossy().into_owned();
                let f = Fake::default();
                let rules = Rules {
                    lookahead: 1,
                    min_prompt: 0,
                    min_gap: 1,
                    ..Rules::default()
                };
                let mut s = Store::new(f.clone(), rules, 1 << 30);
                rows_store::attach(
                    &mut s,
                    Options {
                        root: dir_s.clone(),
                        identity: 7,
                        cap: 1 << 30,
                        daily: 1 << 30,
                        floor: 0,
                        lookahead: 1,
                        spill: Spill::Off,
                        sync_writes: sync,
                        cadence: Some(crate::rows_cadence::Policy::default()),
                        ..Options::default()
                    },
                )
                .unwrap();
                let mut tokens = [0u32; 16];
                for (i, t) in tokens.iter_mut().enumerate() {
                    *t = i as u32 + 1;
                }
                if kind == 2 {
                    tokens[0] = 0x8000_0001;
                }
                f.with(|x| {
                    x.prompt = tokens.to_vec();
                    x.at = 8;
                });
                let picture = Image {
                    pixels: &[],
                    gh: 1,
                    gw: 1,
                    at: 1,
                    tokens: 1,
                    content_size: None,
                    hash: 17,
                };
                let images: &[Image<'_>] = if kind == 0 { &[picture] } else { &[] };
                let frame = if kind == 1 { 7 } else { 0 };
                let heard = Rc::new(RefCell::new(Heard::default()));
                SINK.with(|sink| *sink.borrow_mut() = Some(heard.clone()));
                assert!(s.keep_born_frame(
                    &tokens,
                    8,
                    8,
                    std::ptr::null_mut(),
                    &[],
                    &[],
                    images,
                    frame
                ));
                assert_eq!(1, s.entries.len());
                assert_eq!(1, s.counts.kept);
                assert_eq!(0, s.disk.as_ref().unwrap().queue.len());
                assert!(!s.rows_pending());
                assert_eq!(0, f.0.borrow().gathered);
                assert_eq!(
                    1,
                    heard.borrow().text().matches("ImageConversation").count()
                );
                // A later mark and its repeated warm keep extend the same conversation.
                s.most = 1; // carrying the notice must survive eviction of its only earlier entry
                f.with(|x| x.at = 12);
                for _ in 0..2 {
                    assert!(s.keep_born_frame(
                        &tokens,
                        12,
                        12,
                        std::ptr::null_mut(),
                        &[],
                        &[],
                        images,
                        frame
                    ));
                }
                assert_eq!(2, s.counts.kept);
                assert_eq!(1, s.entries.len());
                assert_eq!(
                    1,
                    heard.borrow().text().matches("ImageConversation").count()
                );
                // A different token prefix is a different conversation, even with the same image.
                tokens[1] = 99;
                f.with(|x| x.prompt = tokens.to_vec());
                assert!(s.keep_born_frame(
                    &tokens,
                    12,
                    12,
                    std::ptr::null_mut(),
                    &[],
                    &[],
                    images,
                    frame
                ));
                assert_eq!(
                    2,
                    heard.borrow().text().matches("ImageConversation").count()
                );
                assert_eq!(0, s.disk.as_ref().unwrap().queue.len());
                assert!(!s.rows_pending());
                assert_eq!(0, f.0.borrow().gathered);
                SINK.with(|sink| *sink.borrow_mut() = None);
                s.clear();
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
    }
}
