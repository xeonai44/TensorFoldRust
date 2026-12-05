//! The lanes backend for a cluster: the leader plans each round and
//! broadcasts it; every rank runs its shard of every row.
//!
//! Port of `zig/src/cluster/backend.zig` (273 lines). The Shard and
//! Drafter vtables become the port's traits; the Leader implements the
//! lanes crate's `Backend` trait over the exchange, its lanes keyed by
//! the stream pointers (the lanes fake's established keying).

use crate::exchange::{self, Exchange};
use crate::round::{self, Row};
use tensorfold_lanes::backend::{Backend, DraftRequest, Feed, Verified, Window};
use tensorfold_lanes::stream::Stream;
use tensorfold_lanes::Error as LaneError;

/// The exchange's failures into the lanes Backend error (the walk's
/// PeerTimeout/TooLarge/Corrupt readings).
fn lane(e: crate::exchange::ExchangeError) -> LaneError {
    LaneError::Backend(format!("{e:?}"))
}
use std::collections::HashMap;

/// One rank's part of the model (Metal, CUDA or the toy): it runs every
/// row of a round through its shard and the collectives (upstream
/// backend.zig:12 Shard — the port's trait).
pub trait Shard {
    /// Rank 0 gets each sampled row's logits in `logits` (rows in round
    /// order, `vocab` floats each).
    fn forward(
        &mut self,
        x: &mut dyn Exchange,
        rows: &[Row],
        logits: Option<&mut [f32]>,
    ) -> Result<(), LaneError>;
    fn keep(&mut self, slot: u32, len: u32);
    fn release(&mut self, slot: u32);
    fn vocab(&self) -> u32;
}

/// The leader's draft head: `depth` guesses after `history` (whose last
/// token sits at position - 1) (upstream backend.zig:26 Drafter — the
/// port's trait).
pub trait Drafter {
    fn guess(
        &mut self,
        history: &[u32],
        sampling: Option<tensorfold_engine::Sampling>,
        position: u64,
        out: &mut [u32],
    ) -> Result<(), LaneError>;
}

/// Apply every command the leader broadcasts until it says stop; any rank
/// but 0 runs this (upstream backend.zig:32 follow).
pub fn follow(x: &mut dyn Exchange, shard: &mut dyn Shard) -> Result<(), LaneError> {
    loop {
        let mut views = vec![Vec::new(); x.size() as usize];
        let bytes = exchange::broadcast(x, 0, &[], &mut views).map_err(lane)?;
        let cmd = round::decode(&bytes).map_err(|_| LaneError::Backend("corrupt round".into()))?;
        apply(shard, &cmd);
        match cmd.kind {
            round::Kind::Round => shard.forward(x, &cmd.rows, None)?,
            round::Kind::Release => {}
            round::Kind::Stop => return Ok(()),
        }
    }
}

fn apply(shard: &mut dyn Shard, cmd: &round::Command) {
    for k in &cmd.keeps {
        shard.keep(k.slot, k.len);
    }
    for s in &cmd.releases {
        shard.release(*s);
    }
}

/// One stream's cluster state (upstream backend.zig:54 Lane).
#[derive(Default)]
struct Lane {
    slot: u32,
    /// Every token fed into the slot's caches, prompt first; a verify's
    /// rows stay until `keep` trims them.
    history: Vec<u32>,
    base: usize,
    rows: Vec<u32>,
    held: Vec<u32>,
    last: Vec<f32>,
}

/// Rank 0: the lanes Backend; each forward is one broadcast command and
/// one round on every rank (upstream backend.zig:65 Leader).
pub struct Leader {
    x: Box<dyn Exchange>,
    shard: Box<dyn Shard>,
    drafter: Option<Box<dyn Drafter>>,
    lanes_by: HashMap<usize, Lane>,
    drawn: Vec<u32>,
    keeps: Vec<round::Keep>,
    next_slot: u32,
    pub rounds: u64,
    pub rows_run: u64,
}

impl Leader {
    pub fn new(x: Box<dyn Exchange>, shard: Box<dyn Shard>) -> Leader {
        Leader {
            x,
            shard,
            drafter: None,
            lanes_by: HashMap::new(),
            drawn: Vec::new(),
            keeps: Vec::new(),
            next_slot: 0,
            rounds: 0,
            rows_run: 0,
        }
    }

    /// Set the drafter (upstream's field assignment).
    pub fn set_drafter(&mut self, d: Box<dyn Drafter>) {
        self.drafter = Some(d);
    }

    /// End every follower's loop (upstream backend.zig:97 stop).
    pub fn stop(&mut self) -> Result<(), LaneError> {
        self.send(
            round::Command {
                kind: round::Kind::Stop,
                ..round::Command::default()
            },
            None,
        )
        .map(|_| ())
    }

    /// One round on every rank: the command (with pending rollbacks),
    /// then this rank's shard; sampled rows' logits back (upstream
    /// backend.zig:102 run).
    pub fn run(&mut self, rows: &[Row]) -> Result<Vec<f32>, LaneError> {
        let sampled = rows.iter().filter(|r| r.sample).count();
        let logits = vec![0f32; sampled * self.shard.vocab() as usize];
        self.rounds += 1;
        self.rows_run += rows.len() as u64;
        self.send(
            round::Command {
                kind: round::Kind::Round,
                number: self.rounds,
                rows: rows.to_vec(),
                ..round::Command::default()
            },
            Some(logits),
        )
    }

    fn send(
        &mut self,
        mut c: round::Command,
        mut logits: Option<Vec<f32>>,
    ) -> Result<Vec<f32>, LaneError> {
        c.keeps = std::mem::take(&mut self.keeps);
        let bytes = round::encode(&c);
        let mut views = vec![Vec::new(); self.x.size() as usize];
        let _ = exchange::broadcast(self.x.as_mut(), 0, &bytes, &mut views).map_err(lane)?;
        apply(self.shard.as_mut(), &c);
        if c.kind == round::Kind::Round {
            self.shard.forward(self.x.as_mut(), &c.rows, logits.as_deref_mut())?;
            return Ok(logits.unwrap_or_default());
        }
        Ok(Vec::new())
    }

    fn lane(&self, s: *mut Stream<'_>) -> &Lane {
        self.lanes_by.get(&(s as usize)).expect("the stream's lane")
    }

    fn lane_mut(&mut self, s: *mut Stream<'_>) -> &mut Lane {
        self.lanes_by.get_mut(&(s as usize)).expect("the stream's lane")
    }

    /// Greedy rows take the lowest id among the largest logits; sampled
    /// rows use the engine's keyed host rule (upstream backend.zig:136
    /// draw).
    pub fn draw(
        &self,
        row: &[f32],
        s: Option<tensorfold_engine::Sampling>,
        position: u64,
    ) -> Result<u32, LaneError> {
        if let Some(st) = s {
            let values: Vec<f64> = row.iter().map(|x| *x as f64).collect();
            let ids: Vec<u64> = (0..row.len() as u64).collect();
            let picked = tensorfold_engine::sampling::choose(&values, &ids, position, st)
                .map_err(|e| LaneError::Backend(e.to_string()))?;
            return Ok(picked as u32);
        }
        let mut best = 0usize;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        Ok(best as u32)
    }

    fn handle(&mut self, token: u32) -> u64 {
        self.drawn.push(token);
        self.drawn.len() as u64 - 1
    }

    fn value(&self, feed: Feed) -> u32 {
        match feed {
            Feed::Handle(h) => self.drawn[h as usize],
            Feed::Value(v) => v,
        }
    }
}

impl Leader {
    /// The stream behind the engine's pointer.
    ///
    /// # Safety
    ///
    /// The pointer is a live, boxed stream (the lanes crate's
    /// invariants).
    unsafe fn stream<'s>(s: *mut Stream<'s>) -> &'s mut Stream<'s> {
        unsafe { &mut *s }
    }
}

// the walks' stream derefs: the pointers are the engine's (the crate's
// invariants; the Safety notes sit at each use)
#[allow(clippy::not_unsafe_ptr_arg_deref)]
impl Backend for Leader {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), LaneError> {
        // Safety: the lanes engine's live stream pointer.
        let stream = unsafe { Self::stream(s) };
        let slot = self.next_slot;
        self.next_slot += 1;
        let mut ln = Lane {
            slot,
            ..Lane::default()
        };
        ln.history.extend_from_slice(stream.prompt());
        let mut rows: Vec<Row> = Vec::with_capacity(stream.prompt().len());
        for (i, t) in stream.prompt().iter().enumerate() {
            rows.push(Row {
                slot: ln.slot,
                token: *t,
                index: i as u32,
                sample: i + 1 == stream.prompt().len(),
            });
        }
        ln.last = self.run(&rows)?;
        self.lanes_by.insert(s as usize, ln);
        Ok(())
    }

    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, LaneError> {
        let (last, sampling, history_len) = {
            let ln = self.lane(s);
            if position != ln.history.len() as u64 {
                return Err(LaneError::Backend("position mismatch".into()));
            }
            (ln.last.clone(), stream_sampling(s), ln.history.len())
        };
        let drawn = self.draw(&last, sampling, position)?;
        let _ = history_len;
        Ok(self.handle(drawn))
    }

    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, LaneError> {
        let (t, history_len, sampling) = {
            let ln = self.lane(s);
            if position != ln.history.len() as u64 + 1 {
                return Err(LaneError::Backend("position mismatch".into()));
            }
            (self.value(feed), ln.history.len(), stream_sampling(s))
        };
        let slot = self.lane(s).slot;
        let logits = self.run(&[Row {
            slot,
            token: t,
            index: history_len as u32,
            sample: true,
        }])?;
        self.lane_mut(s).history.push(t);
        let drawn = self.draw(&logits, sampling, position)?;
        Ok(self.handle(drawn))
    }

    fn read(&mut self, h: u64) -> Result<u32, LaneError> {
        Ok(self.drawn[h as usize])
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), LaneError> {
        let mut rows: Vec<Row> = Vec::new();
        for (w, o) in windows.iter().zip(out.iter_mut()) {
            if w.parents.is_some() {
                return Err(LaneError::Backend("tree windows unsupported".into()));
            }
            // the lane's rows built and the drafts copied (upstream's
            // single pass; the port splits the mutable lane from the
            // drafts' copy through the same lane)
            let (slot, base, rows_len) = {
                let ln = self.lane_mut(w.stream);
                ln.base = ln.history.len();
                ln.rows.clear();
                ln.rows.push(w.pending);
                if w.held > 0 {
                    ln.rows.extend_from_slice(&ln.held[..w.held as usize]);
                } else {
                    ln.rows.extend_from_slice(w.tokens);
                }
                o.drafts.copy_from_slice(&ln.rows[1..]);
                (ln.slot, ln.base, ln.rows.clone())
            };
            for (r, t) in rows_len.iter().enumerate() {
                if w.positions[r] != (base + r + 1) as u64 {
                    return Err(LaneError::Backend("position mismatch".into()));
                }
                rows.push(Row {
                    slot,
                    token: *t,
                    index: (base + r) as u32,
                    sample: true,
                });
            }
        }
        let logits = self.run(&rows)?;
        let vocab = self.shard.vocab() as usize;
        let mut k = 0usize;
        for (w, o) in windows.iter().zip(out.iter_mut()) {
            let (rows_copy, sampling) = {
                let ln = self.lane(w.stream);
                (ln.rows.clone(), stream_sampling(w.stream))
            };
            for r in 0..rows_copy.len() {
                let drawn = self.draw(
                    &logits[k * vocab..(k + 1) * vocab],
                    sampling,
                    w.positions[r],
                )?;
                o.sampled[r] = drawn;
                k += 1;
            }
            self.lane_mut(w.stream)
                .history
                .extend_from_slice(&rows_copy);
        }
        Ok(())
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), LaneError> {
        for (w, path) in windows.iter().zip(paths.iter()) {
            for (i, r) in path.iter().enumerate() {
                if *r != i as u32 {
                    return Err(LaneError::Backend("tree windows unsupported".into()));
                }
            }
            let (slot, base, history_len) = {
                let ln = self.lane(w.stream);
                (ln.slot, ln.base, ln.history.len())
            };
            self.lane_mut(w.stream)
                .history
                .truncate(base + path.len());
            let len = self.lane(w.stream).history.len() as u32;
            self.keeps.push(round::Keep { slot, len });
            let _ = history_len;
        }
        Ok(())
    }

    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), LaneError> {
        for r in requests {
            let (history_head, rows, history, sampling) = {
                let ln = self.lane(r.stream);
                (
                    ln.history[..ln.base].to_vec(),
                    ln.rows.clone(),
                    ln.history.clone(),
                    stream_sampling(r.stream),
                )
            };
            let mut guess: Vec<u32> = Vec::new();
            if let Some(path) = r.rows {
                guess.extend_from_slice(&history_head);
                for row in path {
                    guess.push(rows[*row as usize]);
                }
            } else {
                guess.extend_from_slice(&history);
            }
            if r.position != guess.len() as u64 + 1 {
                return Err(LaneError::Backend("position mismatch".into()));
            }
            guess.push(match r.first {
                Some(f) => self.value(f),
                None => *r.follow.last().expect("the follow's last"),
            });
            let depth = r.depth as usize;
            let mut held = std::mem::take(&mut self.lane_mut(r.stream).held);
            held.resize(depth, 0);
            let Some(d) = self.drafter.as_deref_mut() else {
                self.lane_mut(r.stream).held = held;
                return Err(LaneError::Backend("no drafter".into()));
            };
            let result = d.guess(&guess, sampling, r.position, &mut held);
            self.lane_mut(r.stream).held = held;
            result?;
        }
        Ok(())
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        let Some(ln) = self.lanes_by.remove(&(s as usize)) else {
            return;
        };
        let _ = self.send(
            round::Command {
                kind: round::Kind::Release,
                releases: vec![ln.slot],
                ..round::Command::default()
            },
            None,
        );
    }
}

/// The stream's sampling (the lanes engine's keyed rule reads it).
fn stream_sampling(s: *mut Stream<'_>) -> Option<tensorfold_engine::Sampling> {
    // Safety: the stream pointer the lanes engine hands back is a live,
    // boxed stream (the crate's invariants).
    unsafe { (*s).sampling }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toy;
    use crate::toy_cluster::{Cluster, Variant};

    /// A draft head that knows the model: one node's own decode, wrong
    /// every fifth position so rollbacks happen (upstream
    /// backend_test.zig:17 Oracle). The full engine-driven suite rides
    /// the remaining exactness tranche.
    #[allow(dead_code)]
    struct Oracle {
        weights: &'static toy::Weights,
    }

    impl Drafter for Oracle {
        fn guess(
            &mut self,
            history: &[u32],
            s: Option<tensorfold_engine::Sampling>,
            position: u64,
            out: &mut [u32],
        ) -> Result<(), LaneError> {
            let toks = decode(self.weights, history, s, out.len());
            for (j, pair) in out.iter_mut().zip(toks.iter()).enumerate() {
                let (d, t) = pair;
                *d = if (position as usize + j) % 5 == 0 {
                    (*t + 1) % self.weights.dims.vocab
                } else {
                    *t
                };
            }
            Ok(())
        }
    }

    /// One node feeding `history` and drawing `n` tokens one at a time:
    /// the model's own decode (upstream backend_test.zig:33 decode).
    pub(crate) fn decode(
        w: &'static toy::Weights,
        history: &[u32],
        s: Option<tensorfold_engine::Sampling>,
        n: usize,
    ) -> Vec<u32> {
        let mut c = Cluster::new(toy::Weights::init(w.dims, 1), 1, Variant::default());
        let rows: Vec<Row> = history
            .iter()
            .enumerate()
            .map(|(i, t)| Row {
                slot: 0,
                token: *t,
                index: i as u32,
                sample: i + 1 == history.len(),
            })
            .collect();
        let mut logits = c.run(&rows);
        let mut out = Vec::with_capacity(n);
        for j in 0..n {
            let t = c.leader.draw(&logits, s, history.len() as u64 + j as u64).unwrap();
            out.push(t);
            logits = c.run(&[Row {
                slot: 0,
                token: t,
                index: (history.len() + j) as u32,
                sample: true,
            }]);
        }
        c.stop();
        out
    }

    /// (upstream backend_test.zig:51 config — the lanes Model's fields)
    #[allow(dead_code)]
    fn config() -> tensorfold_lanes::Config {
        let mut costs: Vec<tensorfold_lanes::Cost> = Vec::new();
        for width in 1..16usize {
            costs.push(tensorfold_lanes::Cost {
                width: width as u32,
                ms: 5.0 + 0.8 * width as f64,
            });
        }
        let m = tensorfold_lanes::config::Model {
            exact_width: 16,
            gpu_tokens: true,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: 4,
            window_costs: &costs,
            mtp_step_ms: 0.5,
            hidden_rows: true,
            batch_rows: 32,
            max_streams: 8,
            draft_streams: true,
            ..tensorfold_lanes::config::Model::default()
        };
        tensorfold_lanes::Config::new(&m, 16, 15).unwrap()
    }

    #[test]
    fn one_node_decodes_its_own_tokens() {
        // the decode walk's shape (upstream backend_test.zig:33)
        let weights: &'static toy::Weights =
            Box::leak(Box::new(toy::Weights::init(toy::Dims::default(), 1)));
        let toks = decode(weights, &[3, 14, 15], None, 4);
        assert_eq!(toks.len(), 4);
    }
}

#[cfg(test)]
mod engine_tests {
    use super::*;
    use crate::toy;
    use crate::toy_cluster::{Cluster, Variant};
    use tensorfold_lanes::backend::{Clock, FixedClock};
    use tensorfold_lanes::config::{Config, Model};
    use tensorfold_lanes::{Engine, Stream};

    /// A draft head that knows the model: one node's own decode, wrong
    /// every fifth position so rollbacks happen (upstream
    /// backend_test.zig:17 Oracle).
    struct Oracle {
        weights: &'static toy::Weights,
    }

    impl crate::backend::Drafter for Oracle {
        fn guess(
            &mut self,
            history: &[u32],
            s: Option<tensorfold_engine::Sampling>,
            position: u64,
            out: &mut [u32],
        ) -> Result<(), LaneError> {
            let toks = engine_tests::decode(self.weights, history, s, out.len());
            for (j, pair) in out.iter_mut().zip(toks.iter()).enumerate() {
                let (d, t) = pair;
                *d = if (position as usize + j) % 5 == 0 {
                    (*t + 1) % self.weights.dims.vocab
                } else {
                    *t
                };
            }
            Ok(())
        }
    }

    /// One node feeding `history` and drawing `n` tokens one at a time:
    /// the model's own decode (upstream backend_test.zig:33 decode).
    pub(crate) fn decode(
        w: &'static toy::Weights,
        history: &[u32],
        s: Option<tensorfold_engine::Sampling>,
        n: usize,
    ) -> Vec<u32> {
        let mut c = Cluster::new(toy::Weights::init(w.dims, 1), 1, Variant::default());
        let rows: Vec<Row> = history
            .iter()
            .enumerate()
            .map(|(i, t)| Row {
                slot: 0,
                token: *t,
                index: i as u32,
                sample: i + 1 == history.len(),
            })
            .collect();
        let mut logits = c.run(&rows);
        let mut out = Vec::with_capacity(n);
        for j in 0..n {
            let t = c
                .leader
                .draw(&logits, s, history.len() as u64 + j as u64)
                .unwrap();
            out.push(t);
            logits = c.run(&[Row {
                slot: 0,
                token: t,
                index: (history.len() + j) as u32,
                sample: true,
            }]);
        }
        c.stop();
        out
    }

    /// (upstream backend_test.zig:51 config — the lanes Model's fields)
    fn config() -> Config {
        let mut costs: Vec<tensorfold_lanes::Cost> = Vec::new();
        for width in 1..16usize {
            costs.push(tensorfold_lanes::Cost {
                width: width as u32,
                ms: 5.0 + 0.8 * width as f64,
            });
        }
        let m = Model {
            exact_width: 16,
            gpu_tokens: true,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: 4,
            window_costs: &costs,
            mtp_step_ms: 0.5,
            hidden_rows: true,
            batch_rows: 32,
            max_streams: 8,
            draft_streams: true,
            ..Model::default()
        };
        Config::new(&m, 16, 15).unwrap()
    }

    /// Every case's emitted tokens, admitted together into one engine
    /// over an n-node cluster (upstream backend_test.zig:63 serve).
    struct Case {
        prompt: Vec<u32>,
        max_new: u32,
        sampling: Option<tensorfold_engine::Sampling>,
        drafts: bool,
    }

    fn serve(w: &toy::Weights, n: u32, cases: &[Case], v: Variant) -> Vec<Vec<u32>> {
        let mut cluster = Cluster::new(toy::Weights::init(w.dims, 1), n, v);
        cluster
            .leader
            .set_drafter(Box::new(Oracle {
                weights: unsafe {
                    // the test's own leaked weights (the Oracle reads the
                    // model's real decode)
                    &*(w as *const toy::Weights)
                },
            }));
        let cfg: &'static Config = Box::leak(Box::new(config()));
        let mut clock = FixedClock::default();
        // Safety: the cluster outlives the engine (dropped after the
        // streams drain)
        let backend: &'static mut dyn Backend =
            unsafe { &mut *(&mut cluster.leader as *mut Leader) };
        let clock: &'static mut dyn Clock =
            unsafe { &mut *(&mut clock as *mut FixedClock) };
        let mut engine = Engine::init(cfg, backend, clock);
        let mut streams: Vec<Box<Stream<'static>>> = Vec::new();
        for k in cases {
            let prompt: &'static [u32] = Box::leak(k.prompt.clone().into_boxed_slice());
            let spec = tensorfold_lanes::stream::Spec::new("s", prompt, k.max_new);
            let mut s = Stream::init(spec);
            // the fields Spec::new leaves default but the test sets
            s.sampling = k.sampling;
            s.drafts = k.drafts;
            streams.push(Box::new(s));
        }
        for s in &mut streams {
            // Safety: each Box'd stream lives until the engine drains it
            unsafe { engine.add_stream(&mut **s) }.unwrap();
        }
        while engine.active_count() > 0 {
            engine.step().unwrap();
        }
        streams.iter().map(|s| s.emitted().to_vec()).collect()
    }

    const P1: [u32; 8] = [3, 14, 15, 92, 65, 35, 89, 79];
    const P2: [u32; 10] = [27, 18, 28, 18, 28, 45, 90, 45, 23, 53];
    const HOT: tensorfold_engine::Sampling = tensorfold_engine::Sampling {
        seed: 77,
        temperature: 0.8,
        top_p: 0.95,
        top_k: 0,
        min_p: 0.0,
    };

    /// Slot 0's next row's logits: alone, or in a round with slot 1's
    /// window and slot 2's prompt chunk; at `n` nodes (upstream
    /// backend_test.zig:132 rowBits).
    fn row_bits(w: &'static toy::Weights, n: u32, mixed: bool, v: Variant) -> Vec<u32> {
        let mut c = Cluster::new(toy::Weights::init(w.dims, 3), n, v);
        for (slot, p) in [&P1[..], &P2[..]].iter().enumerate() {
            let rows: Vec<Row> = p
                .iter()
                .enumerate()
                .map(|(i, t)| Row {
                    slot: slot as u32,
                    token: *t,
                    index: i as u32,
                    sample: false,
                })
                .collect();
            c.run(&rows);
        }
        let target = Row {
            slot: 0,
            token: 41,
            index: P1.len() as u32,
            sample: true,
        };
        let rows: Vec<Row> = if !mixed {
            vec![target]
        } else {
            vec![
                Row { slot: 1, token: 7, index: P2.len() as u32, sample: true },
                Row { slot: 1, token: 8, index: P2.len() as u32 + 1, sample: true },
                target,
                Row { slot: 2, token: 5, index: 0, sample: false },
                Row { slot: 2, token: 6, index: 1, sample: false },
                Row { slot: 2, token: 9, index: 2, sample: true },
            ]
        };
        let logits = c.run(&rows);
        let at = if mixed { 2 } else { 0 };
        let vocab = w.dims.vocab as usize;
        logits[at * vocab..(at + 1) * vocab]
            .iter()
            .map(|x| x.to_bits())
            .collect()
    }

    #[test]
    fn a_rows_logits_are_the_same_bits_alone_beside_other_streams_rows_and_a_prompt_chunk_and_at_1_or_4_nodes() {
        // upstream backend_test.zig:160's test
        let w = toy::Weights::init(toy::Dims::default(), 3);
        let weights: &'static toy::Weights = Box::leak(Box::new(w));
        let solo = row_bits(weights, 4, false, Variant::default());
        for (n, mixed) in [(4u32, true), (1, false), (1, true), (2, true)] {
            let got = row_bits(weights, n, mixed, Variant::default());
            assert_eq!(solo, got);
        }
        let naive_one = row_bits(weights, 1, false, Variant { naive: true, ..Variant::default() });
        let naive_four = row_bits(weights, 4, false, Variant { naive: true, ..Variant::default() });
        assert_ne!(naive_one, naive_four);
    }

    #[test]
    fn the_same_rounds_over_the_fabrics_one_sided_channel_four_ranks_emit_what_the_memory_exchange_does() {
        // upstream backend_test.zig:178's test
        let w = toy::Weights::init(toy::Dims::default(), 4);
        let weights: &'static toy::Weights = Box::leak(Box::new(w));
        let cases = [
            Case { prompt: P1.to_vec(), max_new: 24, sampling: None, drafts: true },
            Case { prompt: P2.to_vec(), max_new: 16, sampling: Some(HOT), drafts: true },
        ];
        let mem = serve(weights, 4, &cases, Variant::default());
        let fab = serve(weights, 4, &cases, Variant { fabric: true, ..Variant::default() });
        for (x, y) in mem.iter().zip(fab.iter()) {
            assert_eq!(x, y);
        }
        let bits = row_bits(weights, 4, true, Variant { fabric: true, ..Variant::default() });
        let solo = row_bits(weights, 1, false, Variant::default());
        assert_eq!(solo, bits);
    }

    #[test]
    fn by_streams_split_sums_two_sided_the_same_bits_at_1_to_4_nodes_the_same_tokens_at_4() {
        // upstream backend_test.zig:195's test
        let w = toy::Weights::init(toy::Dims::default(), 5);
        let weights: &'static toy::Weights = Box::leak(Box::new(w));
        let solo = row_bits(weights, 1, false, Variant::default());
        let variants = [
            Variant { by_streams: true, ..Variant::default() },
            Variant { split_sums: true, ..Variant::default() },
            Variant { by_streams: true, split_sums: true, ..Variant::default() },
            Variant { by_streams: true, fabric: true, ..Variant::default() },
            Variant { two_sided: true, ..Variant::default() },
            Variant { two_sided: true, by_streams: true, split_sums: true, ..Variant::default() },
        ];
        for v in variants {
            for n in [1u32, 2, 3, 4] {
                let got = row_bits(weights, n, true, v);
                assert_eq!(solo, got);
            }
        }
        let cases = [
            Case { prompt: P1.to_vec(), max_new: 24, sampling: None, drafts: true },
            Case { prompt: P2.to_vec(), max_new: 16, sampling: Some(HOT), drafts: true },
        ];
        let plain = serve(weights, 4, &cases, Variant::default());
        let dp = serve(
            weights,
            4,
            &cases,
            Variant { by_streams: true, split_sums: true, ..Variant::default() },
        );
        for (x, y) in plain.iter().zip(dp.iter()) {
            assert_eq!(x, y);
        }
        let tb = serve(
            weights,
            4,
            &cases,
            Variant { two_sided: true, by_streams: true, split_sums: true, ..Variant::default() },
        );
        for (x, y) in plain.iter().zip(tb.iter()) {
            assert_eq!(x, y);
        }
    }

    #[test]
    fn every_expert_split_by_its_intermediate_columns_the_same_bits_at_1_2_3_and_4_nodes() {
        // upstream backend_test.zig:218's test
        let w = toy::Weights::init(toy::Dims::default(), 8);
        let weights: &'static toy::Weights = Box::leak(Box::new(w));
        let one = row_bits(weights, 1, false, Variant { split_experts: true, ..Variant::default() });
        for v in [
            Variant { split_experts: true, ..Variant::default() },
            Variant { split_experts: true, split_sums: true, two_sided: true, ..Variant::default() },
        ] {
            for n in [2u32, 3, 4] {
                let got = row_bits(weights, n, true, v);
                assert_eq!(one, got);
            }
        }
        let cases = [
            Case { prompt: P1.to_vec(), max_new: 24, sampling: None, drafts: true },
            Case { prompt: P2.to_vec(), max_new: 16, sampling: Some(HOT), drafts: true },
        ];
        let four = serve(
            weights,
            4,
            &cases,
            Variant { split_experts: true, two_sided: true, ..Variant::default() },
        );
        let solo = serve(
            weights,
            4,
            &cases[0..1],
            Variant { split_experts: true, ..Variant::default() },
        );
        let plain = serve(
            weights,
            2,
            &[Case { prompt: P1.to_vec(), max_new: 24, sampling: None, drafts: false }],
            Variant { split_experts: true, ..Variant::default() },
        );
        assert_eq!(solo[0], four[0]);
        assert_eq!(plain[0], four[0]);
    }

    #[test]
    fn one_two_and_four_nodes_emit_the_same_tokens_two_streams_sharing_rounds_commit_what_each_commits_alone() {
        // upstream backend_test.zig:111's test
        let w = toy::Weights::init(toy::Dims::default(), 2);
        let weights: &'static toy::Weights = Box::leak(Box::new(w));
        let cases = [
            Case {
                prompt: P1.to_vec(),
                max_new: 24,
                sampling: None,
                drafts: true,
            },
            Case {
                prompt: P2.to_vec(),
                max_new: 20,
                sampling: Some(HOT),
                drafts: true,
            },
        ];
        let four = serve(weights, 4, &cases, Variant::default());
        for n in [1u32, 2] {
            let fewer = serve(weights, n, &cases, Variant::default());
            for (x, y) in four.iter().zip(fewer.iter()) {
                assert_eq!(x, y);
            }
        }
        let one = serve(weights, 4, &cases[0..1], Variant::default());
        let two = serve(weights, 4, &cases[1..2], Variant::default());
        assert_eq!(one[0], four[0]);
        assert_eq!(two[0], four[1]);
    }

    #[test]
    fn four_nodes_drafted_rounds_commit_the_models_own_decode_greedy() {
        // upstream backend_test.zig:94's greedy half
        let w = toy::Weights::init(toy::Dims::default(), 1);
        let drafted = serve(&w, 4, &[Case {
            prompt: P1.to_vec(),
            max_new: 24,
            sampling: None,
            drafts: true,
        }], Variant::default());
        let plain = serve(&w, 4, &[Case {
            prompt: P1.to_vec(),
            max_new: 24,
            sampling: None,
            drafts: false,
        }], Variant::default());
        let own = decode(
            leak_weights(&w),
            &P1,
            None,
            drafted[0].len(),
        );
        assert_eq!(plain[0], drafted[0]);
        assert_eq!(own, drafted[0]);
    }

    fn leak_weights(w: &toy::Weights) -> &'static toy::Weights {
        Box::leak(Box::new(toy::Weights::init(w.dims, 1)))
    }
}
