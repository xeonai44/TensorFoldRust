//! Each state the store drops as it opens is said on the log with its cause;
//! the earlier states left still restore.
//!
//! Port of `zig/src/core/rows_drop_test.zig` (248 lines): its store walk is
//! mirrored; the failing-allocator walk is not ported (Rust has no failing
//! allocator seam) and the Dropped-unit walk lives in `rows_dropped`'s tests.

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Rules, Store};
    use crate::rows_fake::{Fake, fresh};
    use crate::rows_io::now_ns;
    use crate::rows_store::{self, Options, Rows};
    use tensorfold_core::prompt_cache_note::{Heard, SINK};
    use tensorfold_core::rows_chain;
    use tensorfold_core::rows_file;
    use tensorfold_core::rows_write_sync::Want;

    const ATS: [u32; 3] = [800, 1400, 2000];
    const FAILED: &str = "imprint: a disk state failed its check (RowsRead); it is forgotten\n";
    const MISSING: &str = "imprint: a disk state is missing one of its blocks; it is forgotten\n";
    const WHY: &str = " (a state's file is gone, or a write was cut short)\n";

    fn rules() -> Rules {
        Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            ..Rules::default()
        }
    }

    fn options(dir: &str) -> Options {
        Options {
            sync_writes: true,
            root: dir.to_string(),
            identity: 7,
            cap: 1 << 34,
            floor: 0,
            daily: 1 << 40,
            lookahead: 1,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    fn root(tag: &str) -> String {
        let dir = std::env::temp_dir().join(format!("tf-rows-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.to_string_lossy().into_owned()
    }

    fn request(f: &Fake, s: &mut Store<Fake>, p: &[u32], history: u32) -> (u32, u64) {
        f.with(|x| x.prompt = p.to_vec());
        let (starts, spans) = {
            let x = f.0.borrow();
            (x.starts.clone(), x.spans.clone())
        };
        let plan = s.begin(p, history, &[], &starts, std::ptr::null_mut(), &spans);
        let mut fam = f.clone();
        let sum = fam.pass(s, &plan);
        (plan.from, sum)
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Fault {
        Truncate,
        Lose,
        Rename,
        Delete,
        Flip,
    }

    #[derive(Clone, Copy)]
    struct Plant {
        at: u32,
        fault: Fault,
    }

    fn lost(plants: &[Plant], at: u32) -> bool {
        plants
            .iter()
            .any(|x| x.at == at && x.fault != Fault::Flip)
    }

    fn unnamed(r: &Rows, family: &mut Fake, plants: &[Plant]) -> usize {
        let mut kept: Vec<Want> = Vec::new();
        for s in &r.states {
            if !lost(plants, s.at) {
                r.wants_of(family, s, &mut kept).unwrap();
            }
        }
        let mut n: usize = 0;
        for b in r.blocks.keys() {
            if !kept.iter().any(|w| &rows_chain::stem(w.name) == b) {
                n += 1;
            }
        }
        for x in plants {
            if x.fault == Fault::Delete {
                n -= 1;
            }
        }
        n
    }

    /// A state's own file cut in half, deleted or its name's first byte
    /// flipped; a block only it names deleted or flipped.
    fn plant(r: &Rows, family: &mut Fake, x: Plant) {
        let Some(i) = r.states.iter().position(|s| s.at == x.at) else {
            panic!("the planted state has no file");
        };
        let own = matches!(x.fault, Fault::Truncate | Fault::Lose | Fault::Rename);
        let (stem, ext) = if own {
            (
                std::str::from_utf8(&rows_chain::hex(&r.states[i].name))
                    .unwrap()
                    .to_string(),
                ".st",
            )
        } else {
            let name = only_block(r, family, i);
            (
                std::str::from_utf8(&rows_chain::hex(&name))
                    .unwrap()
                    .to_string(),
                ".blk",
            )
        };
        let p = rows_file::path(&r.dir, &stem, ext, false);
        if matches!(x.fault, Fault::Delete | Fault::Lose) {
            std::fs::remove_file(&p).unwrap();
            return;
        }
        use std::io::{Read, Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&p)
            .unwrap();
        let end = f.metadata().unwrap().len();
        if x.fault == Fault::Truncate {
            f.set_len(end / 2).unwrap();
            return;
        }
        let at = if x.fault == Fault::Rename {
            end - std::mem::size_of::<rows_file::Trailer>() as u64
                + std::mem::offset_of!(rows_file::Trailer, name) as u64
        } else {
            100
        };
        f.seek(SeekFrom::Start(at)).unwrap();
        let mut b = [0u8; 1];
        f.read_exact(&mut b).unwrap();
        b[0] ^= 0xff;
        f.seek(SeekFrom::Start(at)).unwrap();
        f.write_all(&b).unwrap();
    }

    fn only_block(r: &Rows, family: &mut Fake, i: usize) -> rows_chain::Name {
        let mut mine: Vec<Want> = Vec::new();
        let mut others: Vec<Want> = Vec::new();
        for (j, s) in r.states.iter().enumerate() {
            if j == i {
                r.wants_of(family, s, &mut mine).unwrap();
            } else {
                r.wants_of(family, s, &mut others).unwrap();
            }
        }
        for w in &mine {
            if !others.iter().any(|o| o.name == w.name) {
                return w.name;
            }
        }
        panic!("a state's own block");
    }

    fn files(dir: &str, ext: &str) -> usize {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return 0;
        };
        rd.filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(ext))
            .count()
    }

    /// Mirrors `rows_drop_test.zig:120`.
    #[test]
    fn each_state_dropped_at_open_is_said_with_its_cause_and_the_earlier_state_still_restores() {
        let p: Vec<u32> = (0..2100).map(|i| 50_000 + i).collect();
        struct Case {
            plants: Vec<Plant>,
            opened: String,
            read: &'static str,
            from: u32,
        }
        let pf = |at, fault| Plant { at, fault };
        let cases = [
            Case {
                plants: vec![],
                opened: String::new(),
                read: "",
                from: 2000,
            },
            Case {
                plants: vec![pf(2000, Fault::Truncate)],
                opened: FAILED.to_string(),
                read: "",
                from: 1400,
            },
            // with its own file gone the state is never known: only the blocks
            // only it named are said, as they go
            Case {
                plants: vec![pf(2000, Fault::Lose)],
                opened: String::new(),
                read: "",
                from: 1400,
            },
            Case {
                plants: vec![pf(2000, Fault::Rename)],
                opened: FAILED.to_string(),
                read: "",
                from: 1400,
            },
            Case {
                plants: vec![pf(2000, Fault::Delete)],
                opened: MISSING.to_string(),
                read: "",
                from: 1400,
            },
            Case {
                plants: vec![pf(2000, Fault::Truncate), pf(1400, Fault::Rename)],
                opened:
                    "imprint: 2 disk states failed their check (RowsRead); they are forgotten\n"
                        .to_string(),
                read: "",
                from: 800,
            },
            Case {
                plants: vec![pf(1400, Fault::Truncate), pf(2000, Fault::Delete)],
                opened: format!("{FAILED}{MISSING}"),
                read: "",
                from: 800,
            },
            // a flipped byte is found only as the state is read, by the
            // read's own check, which says so
            Case {
                plants: vec![pf(2000, Fault::Flip)],
                opened: String::new(),
                read: "imprint: a disk block failed its check (RowsHash); it and the states naming it are forgotten\ndisk restore of 2000 tokens failed (RowsHash); trying one shorter kept state\n",
                from: 1400,
            },
        ];
        for (n, c) in cases.iter().enumerate() {
            let dir = root(&format!("store-drop{n}"));
            let f = Fake::default();
            let gone = {
                let mut store = Store::new(f.clone(), rules(), 1 << 30);
                rows_store::attach(&mut store, options(&dir)).unwrap();
                for at in ATS {
                    let (_, sum) = request(&f, &mut store, &p[..at as usize + 1], at);
                    assert_eq!(sum, fresh(&p[..at as usize + 1]));
                    let _ = store.rows_drain(now_ns() + 3_000_000_000);
                }
                let Store {
                    disk, family, ..
                } = &mut store;
                let r = disk.as_mut().unwrap();
                let mut i = 0usize;
                while i < r.states.len() {
                    // the states kept at each earlier prompt's end go: these three stay
                    if !ATS.contains(&r.states[i].at) {
                        r.remove(family, i);
                    } else {
                        i += 1;
                    }
                }
                let kept: Vec<u32> = r.states.iter().map(|st| st.at).collect();
                assert_eq!(ATS.as_slice(), kept.as_slice());
                let k = unnamed(r, family, &c.plants);
                for x in &c.plants {
                    plant(r, family, *x);
                }
                k
            };
            let removed = if gone == 0 {
                String::new()
            } else if gone == 1 {
                format!("imprint: a disk block no kept state names is removed{WHY}")
            } else {
                format!("imprint: {gone} disk blocks no kept state names are removed{WHY}")
            };
            let heard = std::rc::Rc::new(std::cell::RefCell::new(Heard::default()));
            SINK.with(|s| *s.borrow_mut() = Some(heard.clone()));
            let f2 = Fake::default();
            let mut store = Store::new(f2.clone(), rules(), 1 << 30);
            rows_store::attach(&mut store, options(&dir)).unwrap();
            let text = heard.borrow().text().to_string();
            assert_eq!(format!("{}{}", c.opened, removed), text);
            let mut drops = 0usize;
            for at in ATS {
                drops += usize::from(lost(&c.plants, at));
            }
            {
                let r = store.disk.as_ref().unwrap();
                for at in ATS {
                    assert_eq!(!lost(&c.plants, at), r.states.iter().any(|s| s.at == at));
                }
                assert_eq!(ATS.len() - drops, r.states.len());
                assert_eq!(r.states.len(), files(&r.dir, ".st"));
                assert_eq!(r.blocks.len(), files(&r.dir, ".blk"));
            }
            heard.borrow_mut().bytes.clear();
            let selected = crate::rows_read::resumable(&mut store, &p[..2050], &[], &[]);
            assert_eq!(
                if c.read.is_empty() { c.from } else { 2000 },
                selected.disk
            );
            assert_eq!(0, store.disk.as_ref().unwrap().counts.failed);
            let (from, sum) = request(&f2, &mut store, &p[..2050], 2049);
            assert_eq!(c.read, heard.borrow().text());
            assert_eq!(c.from, from);
            assert_eq!(
                u64::from(!c.read.is_empty()),
                store.disk.as_ref().unwrap().counts.failed
            );
            assert_eq!(1, store.disk.as_ref().unwrap().counts.reads);
            assert!(f2.0.borrow().restored_ok);
            assert_eq!(fresh(&p[..2050]), sum);
            heard.borrow_mut().bytes.clear();
            let blocks = store.disk.as_ref().unwrap().blocks.len();
            {
                let Store { disk, family, .. } = &mut store;
                let r = disk.as_mut().unwrap();
                while !r.states.is_empty() {
                    r.remove(family, 0);
                }
            }
            assert!(store.disk.as_ref().unwrap().blocks.len() < blocks);
            assert!(heard.borrow().text().is_empty());
            SINK.with(|s| *s.borrow_mut() = None);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
