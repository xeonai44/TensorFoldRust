//! A disk state its family refuses while it scatters: forgotten after one
//! recall; a failing link keeps it.
//!
//! Port of `zig/src/core/rows_refusal_test.zig` (162 lines).

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Rules, Store};
    use crate::rows_fake::{Fake, Fault, fresh};
    use crate::rows_io::{nap, now_ns};
    use crate::rows_prefetch::{self, Limits, Phase, Prefetch};
    use crate::rows_slice::IDLE_SLICE_NS;
    use crate::rows_store::{self, Error, Options, Rows, Spill};
    use tensorfold_core::rows_chain::Name;
    use tensorfold_core::rows_file::{self, Kind};

    const HEAD: u32 = 600;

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
            spill: Spill::Off,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    fn root(tag: &str) -> String {
        let dir = std::env::temp_dir().join(format!("tf-refusal-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.to_string_lossy().into_owned()
    }

    struct Server {
        f: Fake,
        store: Store<Fake>,
    }

    impl Server {
        fn open(dir: &str) -> Server {
            let f = Fake::default();
            let mut store = Store::new(f.clone(), rules(), 1 << 30);
            rows_store::attach(&mut store, options(dir)).unwrap();
            Server { f, store }
        }

        fn close(mut self) {
            self.store.clear();
        }

        fn request(&mut self, p: &[u32], history: u32) -> (u32, u64) {
            self.f.with(|x| x.prompt = p.to_vec());
            let (starts, spans) = {
                let x = self.f.0.borrow();
                (x.starts.clone(), x.spans.clone())
            };
            let plan = self
                .store
                .begin(p, history, &[], &starts, std::ptr::null_mut(), &spans);
            let mut fam = self.f.clone();
            let sum = fam.pass(&mut self.store, &plan);
            (plan.from, sum)
        }
    }

    /// Conversation `c`'s first turn: the shared head, then 300 tokens of its own.
    fn turn(c: u32) -> Vec<u32> {
        (0..HEAD + 300)
            .map(|i| {
                if i < HEAD {
                    1000 + (i * 7 % 997)
                } else {
                    50_000 + c * 10_000 + i
                }
            })
            .collect()
    }

    /// Conversations 1 and 2 written under `dir`, each a state at 800 tokens;
    /// their next turns.
    fn seeded(dir: &str) -> [Vec<u32>; 2] {
        let mut x = Server::open(dir);
        let mut out: Vec<Vec<u32>> = Vec::new();
        for c in 1..=2u32 {
            let first = turn(c);
            let _ = x.request(&first, 800);
            while x.store.rows_step(IDLE_SLICE_NS) {}
            let mut next = first[..801].to_vec();
            next.extend_from_slice(&[4, 4]);
            out.push(next);
        }
        assert_eq!(2, x.store.disk.as_ref().unwrap().states.len());
        x.close();
        [out.remove(0), out.remove(0)]
    }

    fn exists(r: &Rows, name: Name, ext: &str) -> bool {
        let hex = tensorfold_core::rows_chain::hex(&name);
        let Some(stem) = std::str::from_utf8(&hex).ok() else {
            return false;
        };
        let p = rows_file::path(&r.dir, stem, ext, false);
        std::path::Path::new(&p).exists()
    }

    struct Case {
        own: bool,
        err: Error,
        mine: bool,
        other: bool,
    }

    /// `name`'s read once it has finished or failed, or None when it left the list.
    fn settled(p: &Prefetch, name: Name) -> Option<Phase> {
        let until = now_ns() + 5_000_000_000;
        loop {
            let phase = p.phase_of(name);
            if phase.is_none() || matches!(phase, Some(Phase::Ready | Phase::Failed)) {
                return phase;
            }
            if now_ns() >= until {
                return phase;
            }
            nap();
        }
    }

    fn started(p: &Prefetch, store: &mut Store<Fake>, i: usize) {
        let Store { disk, family, .. } = store;
        let r = disk.as_mut().unwrap();
        let name = p.start(r, family, i).expect("read ahead");
        assert_eq!(Some(Phase::Ready), settled(p, name));
    }

    /// Conversation 1's next turn recalled with its copy failing as `c` says,
    /// both disk states read ahead first or not.
    fn recalled(tag: &str, c: &Case, read_ahead: bool) {
        let dir = root(&format!("{tag}-{read_ahead}"));
        let turns = seeded(&dir);
        let mut x = Server::open(&dir);
        let mine = {
            let r = x.store.disk.as_ref().unwrap();
            r.best(&turns[0], &[], &[], 0).expect("conversation 1's state")
        };
        let plan = {
            let r = x.store.disk.as_ref().unwrap();
            let mut fam = x.f.clone();
            rows_prefetch::Plan::of(r, &mut fam, &r.states[mine]).unwrap()
        };
        let own = *plan.pieces.last().unwrap();
        assert_eq!(Kind::State, own.kind);
        let shared = plan.pieces[0];
        assert_eq!(Kind::Block, shared.kind);
        let theirs = {
            let r = x.store.disk.as_ref().unwrap();
            r.best(&turns[1], &[], &[], 0).expect("conversation 2's state")
        };
        let other = x.store.disk.as_ref().unwrap().states[theirs].name;
        let pref = if read_ahead {
            let p = {
                let r = x.store.disk.as_mut().unwrap();
                rows_prefetch::make(r, Limits::default()).expect("a prefetcher")
            };
            started(&p, &mut x.store, mine);
            started(&p, &mut x.store, theirs);
            Some(p)
        } else {
            None
        };
        x.f.with(|f| {
            f.scatters = Some(Fault {
                after: if c.own { plan.pieces.len() - 1 } else { 0 },
                err: c.err.clone(),
            })
        });
        // the failed read leaves the turn to prefill what it would have restored
        let got = x.request(&turns[0], 802);
        assert_eq!(0, got.0);
        assert_eq!(fresh(&turns[0]), got.1);
        {
            let r = x.store.disk.as_ref().unwrap();
            assert_eq!(0, r.counts.reads);
            assert_eq!(u64::from(!c.mine), r.counts.failed);
            assert_eq!(
                usize::from(c.mine) + usize::from(c.other),
                r.states.len()
            );
            assert_eq!(c.mine, r.best(&turns[0], &[], &[], 0).is_some());
            assert_eq!(c.mine, exists(r, own.name, ".st"));
            assert_eq!(c.other, exists(r, other, ".st"));
            assert_eq!(c.mine || c.other, exists(r, shared.name, ".blk"));
        }
        if let Some(p) = &pref {
            let k = p.snapshot().counts;
            assert_eq!(2, k.made);
            assert_eq!(1, k.used);
            // a forgotten state's read is freed there and then, and counted
            // cancelled if nobody used it
            assert_eq!(u64::from(!c.mine) + u64::from(!c.other), k.freed);
            assert_eq!(u64::from(!c.other), k.cancelled);
            assert_eq!(c.mine, settled(p, own.name).is_some());
            assert_eq!(c.other, settled(p, other).is_some());
        }
        x.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn cases() -> Vec<Case> {
        vec![
            // a head block both states name
            Case { own: false, err: Error::SnapshotSize, mine: false, other: false },
            Case { own: false, err: Error::BadKeptRange, mine: false, other: false },
            // the state's own file
            Case { own: true, err: Error::DiskWords, mine: false, other: true },
            Case { own: true, err: Error::KeptWordsDiffer, mine: false, other: true },
            // written by another number of ranks
            Case { own: true, err: Error::DiskWorld, mine: false, other: true },
            // or in another layout
            Case { own: true, err: Error::DiskLayout, mine: false, other: true },
            // a link failing: the disk is fine
            Case { own: true, err: Error::ScatterFailed, mine: true, other: true },
            Case { own: false, err: Error::OutOfMemory, mine: true, other: true },
        ]
    }

    /// Mirrors `rows_refusal_test.zig:146`.
    #[test]
    fn a_state_its_family_refuses_while_it_scatters_is_forgotten_after_one_recall_and_a_failing_link_keeps_it() {
        for (i, c) in cases().iter().enumerate() {
            recalled(&format!("sync{i}"), c, false);
        }
    }

    /// Mirrors `rows_refusal_test.zig:155`.
    #[test]
    fn a_read_ahead_state_its_family_refuses_is_forgotten_after_one_recall_and_its_read_freed_once() {
        for (i, c) in cases().iter().enumerate() {
            recalled(&format!("ahead{i}"), c, true);
        }
    }
}
