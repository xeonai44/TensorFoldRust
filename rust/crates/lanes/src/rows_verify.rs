//! `TF_IMPRINT_VERIFY=1`: a state just written is read back from disk and
//! its image compared, piece by piece, with RAM's.
//!
//! Port of `zig/src/core/rows_verify.zig` (46 lines).

use tensorfold_core::rows_image;

use crate::prompt_cache::{Saved, Snapshots};
use crate::rows_read;
use crate::rows_store::Rows;

const PIECE: u64 = 16 << 20;

/// Disk state `i` read into a new state and compared with `saved`, the kept
/// state it was written from; a line logged.
///
/// Upstream: `rows_verify.zig:11  pub fn state`.
pub fn state<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    i: usize,
    saved: &Saved,
) {
    let at = r.states[i].at;
    if let Err(err) = compare(r, family, i, saved) {
        r.counts.differed += 1;
        crate::rows_write::info(format_args!(
            "imprint verify: {at} tokens read back differ or failed ({})",
            err.name()
        ));
        return;
    }
    r.counts.verified += 1;
    crate::rows_write::info(format_args!(
        "imprint verify: {at} tokens read back byte-equal to the kept state ({} so far)",
        r.counts.verified
    ));
}

fn compare<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    i: usize,
    saved: &Saved,
) -> Result<(), crate::rows_store::Error> {
    let at = r.states[i].at;
    let parts = r.parts(family, at)?;
    let back = rows_read::read(r, family, i)?;
    let result = (|| -> Result<(), crate::rows_store::Error> {
        let mut off: u64 = 0;
        let mut a = vec![0u8; PIECE as usize];
        let mut b = vec![0u8; PIECE as usize];
        for p in &parts {
            let mut done: u64 = 0;
            while done < p.bytes {
                let n = std::cmp::min(PIECE, p.bytes - done);
                let range = [rows_image::Range {
                    off: off + done,
                    len: n,
                }];
                let Some(h) = family.rows_image() else {
                    return Err(crate::rows_store::Error::RowsUnsupported);
                };
                h.gather(saved, &range, &mut a[..n as usize])?;
                // a second borrow after the first hook returns
                let Some(h) = family.rows_image() else {
                    return Err(crate::rows_store::Error::RowsUnsupported);
                };
                h.gather(&back, &range, &mut b[..n as usize])?;
                if a[..n as usize] != b[..n as usize] {
                    return Err(crate::rows_store::Error::RowsRead);
                }
                done += n;
            }
            off += p.bytes;
        }
        Ok(())
    })();
    family.drop_saved(back);
    result
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_cache::{Saved, Seen, StoreError};
    use crate::prompt_cache_miss::Reason;
    use crate::rows_store::{Error, Options, RowsImage};
    use crate::rows_write_sync as sync;
    use std::ffi::c_void;

    struct Img(std::cell::RefCell<Vec<u8>>);

    struct FakeImage {
        parts: Vec<rows_image::Part>,
    }

    impl Snapshots for FakeImage {
        fn bytes(&self, _at: u32) -> u64 {
            0
        }
        fn save(
            &mut self,
            _owner: *mut c_void,
            _at: u32,
        ) -> Result<Saved, StoreError> {
            Ok(Box::new(Img(std::cell::RefCell::new(Vec::new()))))
        }
        fn restore(
            &mut self,
            _owner: *mut c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Ok(())
        }
        fn drop_saved(&mut self, _saved: Saved) {}
        fn saved_ptr(_saved: &Saved) -> *mut c_void {
            std::ptr::null_mut()
        }
        fn rows_image(&mut self) -> Option<&mut dyn RowsImage> {
            Some(self)
        }
    }

    impl RowsImage for FakeImage {
        fn parts(&mut self, _at: u32) -> Result<Vec<rows_image::Part>, Error> {
            Ok(self.parts.clone())
        }
        fn gather(
            &mut self,
            saved: &Saved,
            ranges: &[rows_image::Range],
            out: &mut [u8],
        ) -> Result<(), Error> {
            let img = saved
                .downcast_ref::<Img>()
                .ok_or(Error::RowsWrite)?;
            let bytes = img.0.borrow();
            let mut o = 0usize;
            for r in ranges {
                let len = r.len as usize;
                let off = r.off as usize;
                out[o..o + len].copy_from_slice(&bytes[off..off + len]);
                o += len;
            }
            Ok(())
        }
        fn blank(&mut self, _at: u32) -> Result<Saved, Error> {
            let n = rows_image::image_bytes(&self.parts) as usize;
            Ok(Box::new(Img(std::cell::RefCell::new(vec![0u8; n]))))
        }
        fn scatter(
            &mut self,
            saved: &Saved,
            ranges: &[rows_image::Range],
            input: &[u8],
        ) -> Result<(), Error> {
            let img = saved
                .downcast_ref::<Img>()
                .ok_or(Error::RowsWrite)?;
            let mut bytes = img.0.borrow_mut();
            let mut i = 0usize;
            for r in ranges {
                let len = r.len as usize;
                let off = r.off as usize;
                bytes[off..off + len].copy_from_slice(&input[i..i + len]);
                i += len;
            }
            Ok(())
        }
    }

    fn entry(id: u64, tokens: Vec<u32>, at: u32, img: Vec<u8>) -> crate::prompt_cache::Entry {
        crate::prompt_cache::Entry {
            id,
            serial: 0,
            tokens,
            salt: None,
            decode_spans: Vec::new(),
            at,
            saved: Box::new(Img(std::cell::RefCell::new(img))),
            bytes: 0,
            born: at,
            used: 0,
            resume_credit: 0,
            last: Vec::new(),
            shared: false,
            seen: Seen::default(),
            branched: false,
            rewind: false,
            intermediate: false,
            ext: Vec::new(),
            borrowers: 0,
            images: Vec::new(),
            image_frame: 0,
            image_noted: false,
            expired: false,
            removed_as: Reason::default(),
            gone: crate::why::Reason::Evicted,
        }
    }

    /// The port-added walk writes a state through the sync path, reads it
    /// back into a blank image equal to the kept image, and verifies the
    /// read-back byte for byte with the kept state.
    #[test]
    fn a_state_reads_back_equal_and_verifies() {
        let root = std::env::temp_dir().join(format!("tf-rows-verify-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let at = 512u32;
        let mut fake = FakeImage {
            parts: vec![rows_image::Part {
                bytes: at as u64 * 8,
                row: 8,
                per: 1,
                window: 0,
            }],
        };
        let opts = Options {
            root: root.to_str().unwrap().to_string(),
            identity: 7,
            cap: 1 << 30,
            floor: 0,
            daily: 1 << 40,
            sync_writes: true,
            staging_bytes: 2 << 20,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        };
        let tokens: Vec<u32> = (0..at).collect();
        let pattern: Vec<u8> = (0..(at as usize * 8)).map(|i| (i % 251) as u8).collect();
        let entries = vec![entry(1, tokens.clone(), at, pattern.clone())];
        let mut r = crate::rows_store::Rows::open(&mut fake, opts).unwrap();
        assert_eq!(
            sync::queued_gen(&mut r, &entries, &entries[0], &[], 0),
            crate::rows_write_sync::Queue::Queued
        );
        while sync::step(&mut r, &mut fake, &entries) {}
        assert_eq!(r.states.len(), 1);
        let back = crate::rows_read::read(&mut r, &mut fake, 0).unwrap();
        assert_eq!(
            back.downcast_ref::<Img>().unwrap().0.borrow().as_slice(),
            pattern.as_slice()
        );
        fake.drop_saved(back);
        super::state(&mut r, &mut fake, 0, &entries[0].saved);
        assert_eq!(r.counts.verified, 1);
        assert_eq!(r.counts.differed, 0);
        drop(r);
        let _ = std::fs::remove_dir_all(&root);
    }
}
