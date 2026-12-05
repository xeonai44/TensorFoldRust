//! Where a stream's prompt state comes from: its own prefill (native),
//! or another machine's over the fabric (remote).
//!
//! Port of `zig/src/fabric/prefill_source.zig` (123 lines). Upstream's
//! ctx-pointer vtables become the port's traits: `StateSink` (the
//! put/commit/abort triple), `PrefillSource` (the engine's provider —
//! its `fill` keeps upstream's contract that an error aborts the sink
//! and nothing is kept), and `Trigger` (the in-band prefill request).

use crate::decoder::{self, Client, DecodeError, Expect, Reason};
use crate::manifest;
use std::ffi::c_int;

// macOS and glibc both provide it (upstream prefill_source.zig:7).
unsafe extern "C" {
    fn getentropy(buf: *mut u8, len: usize) -> c_int;
}

/// A remote prefix never counts as the engine's own exact state
/// (upstream prefill_source.zig:11 Provenance).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provenance {
    Native,
    Remote,
}

/// The engine may keep a prompt prefix in its exact cache only when it
/// computed it itself (upstream prefill_source.zig:14 cacheable).
pub fn cacheable(p: Provenance) -> bool {
    p == Provenance::Native
}

/// What a source fills: prompt tokens [0, upto); the backend prefills
/// [upto, prompt_len) and draws the first token itself (upstream
/// prefill_source.zig:19 Offer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offer {
    pub upto: u64,
    pub provenance: Provenance,
}

/// The prefill source's failures (upstream's anyerror shapes the fill
/// walk reports).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrefillError {
    NoEntropy,
    PartialPrefix,
    Trigger(String),
    Decode(DecodeError),
}

/// Opt-in and experimental: off unless the server was started with the
/// fabric, and outside the exactness contract (upstream
/// prefill_source.zig:22 Policy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    pub enabled: bool,
    pub min_prefix: u64,
    pub chunk: u64,
}

impl Default for Policy {
    /// Upstream's field defaults (prefill_source.zig:23-25).
    fn default() -> Policy {
        Policy {
            enabled: false,
            min_prefix: 1024,
            chunk: 512,
        }
    }
}

impl Policy {
    /// The remote prefix for a prompt: whole chunks only, at least one
    /// token left local, nothing below `cached` (upstream
    /// prefill_source.zig:28 upto).
    pub fn upto(&self, prompt_len: u64, cached: u64) -> Option<u64> {
        if !self.enabled || prompt_len < self.min_prefix || self.chunk == 0 {
            return None;
        }
        let n = (prompt_len - 1) / self.chunk * self.chunk;
        if n > cached {
            Some(n)
        } else {
            None
        }
    }
}

/// Where filled state lands: the stream's caches in the backend; nothing
/// is visible to rounds before `commit` (upstream prefill_source.zig:36
/// StateSink — the port's trait, the ctx pointer is `self`).
pub trait StateSink {
    fn put(
        &mut self,
        layer: &manifest::Layer,
        row_start: u64,
        rows: u64,
        bytes: &[u8],
    ) -> Result<(), String>;
    fn commit(&mut self, upto: u64, provenance: Provenance);
    fn abort(&mut self);
}

/// A provider the lane engine asks before Backend.prefill; the engine
/// owns the stream and the caches throughout (upstream
/// prefill_source.zig:44 PrefillSource — the port's trait).
pub trait PrefillSource {
    /// How much of this prompt the source fills now; None leaves the
    /// whole prompt to the backend (upstream prefill_source.zig:50).
    fn offer(&mut self, prompt: &[u32], cached: u64) -> Option<Offer>;

    /// The vtable's fill: the walk itself, which commits on success and
    /// may leave the sink holding partial state on the way out.
    fn fill_attempt(
        &mut self,
        prompt: &[u32],
        offer: Offer,
        sink: &mut dyn StateSink,
    ) -> Result<(), PrefillError>;

    /// Fill prompt[0..offer.upto] through `sink`, then commit; on error
    /// the sink is aborted and nothing is kept (upstream
    /// prefill_source.zig:59-64 fill — the abort centralized here, as
    /// upstream centralizes it in the vtable's caller).
    fn fill(
        &mut self,
        prompt: &[u32],
        offer: Offer,
        sink: &mut dyn StateSink,
    ) -> Result<(), PrefillError> {
        if let Err(err) = self.fill_attempt(prompt, offer, sink) {
            sink.abort();
            return Err(err);
        }
        Ok(())
    }
}

/// Asks a producer to prefill tokens under a handoff id (an in-band
/// request kind once MCDMA's protocol has one; upstream
/// prefill_source.zig:68 Trigger — the port's trait).
pub trait Trigger {
    fn start(&mut self, handoff: [u8; 16], tokens: &[u32]) -> Result<(), String>;
}

/// The fabric's source: one handoff at a time per link, pulled with the
/// decoder into the stream's caches (upstream prefill_source.zig:74
/// Remote). The client and trigger ride the port's traits (upstream's
/// ctx-pointer structs); the allocator field upstream carries rides the
/// port's owned Vecs.
pub struct Remote<'m> {
    pub policy: Policy,
    pub client: &'m mut dyn Client,
    pub trigger: &'m mut dyn Trigger,
    pub model: String,
    busy: bool,
    next_id: u64,
    pub reason: Reason,
}

impl<'m> Remote<'m> {
    /// The defaults upstream's struct literals carry (busy false, the
    /// handoff counter at 1, an empty reason).
    pub fn new(
        policy: Policy,
        client: &'m mut dyn Client,
        trigger: &'m mut dyn Trigger,
        model: &str,
    ) -> Remote<'m> {
        Remote {
            policy,
            client,
            trigger,
            model: model.to_string(),
            busy: false,
            next_id: 1,
            reason: Reason::default(),
        }
    }
}

impl<'m> PrefillSource for Remote<'m> {
    fn offer(&mut self, prompt: &[u32], cached: u64) -> Option<Offer> {
        // upstream prefill_source.zig:88 offerFn
        if self.busy || self.client.poisoned() {
            return None;
        }
        let n = self.policy.upto(prompt.len() as u64, cached)?;
        Some(Offer {
            upto: n,
            provenance: Provenance::Remote,
        })
    }

    fn fill_attempt(
        &mut self,
        prompt: &[u32],
        o: Offer,
        sink: &mut dyn StateSink,
    ) -> Result<(), PrefillError> {
        // upstream prefill_source.zig:95 fillFn — busy rides the whole
        // walk (upstream's defer)
        self.busy = true;
        let out = self.walk(prompt, o, sink);
        self.busy = false;
        out
    }
}

impl<'m> Remote<'m> {
    fn walk(
        &mut self,
        prompt: &[u32],
        o: Offer,
        sink: &mut dyn StateSink,
    ) -> Result<(), PrefillError> {
        let mut id = [0u8; 16];
        if unsafe { getentropy(id.as_mut_ptr(), 8) } != 0 {
            return Err(PrefillError::NoEntropy);
        }
        id[8..16].copy_from_slice(&self.next_id.to_le_bytes());
        self.next_id += 1;
        let tokens = &prompt[..o.upto as usize];
        self.trigger.start(id, tokens).map_err(PrefillError::Trigger)?;
        // the sink's put through the decoder's Sink (upstream
        // prefill_source.zig:107's pass bridge)
        let mut pass = SinkPass { sink };
        let expect = Expect {
            model: self.model.clone(),
            tokens: tokens.to_vec(),
            ..Expect::default()
        };
        let got = decoder::pull(&mut *self.client, id, &expect, &mut pass, &mut self.reason)
            .map_err(PrefillError::Decode)?;
        // the producer drew a token itself, so this is not the prompt's
        // plain prefix — the exactness contract refuses it (upstream
        // prefill_source.zig:109)
        if got.manifest.first_token != 0 {
            return Err(PrefillError::PartialPrefix);
        }
        sink.commit(o.upto, Provenance::Remote);
        Ok(())
    }
}

/// The decoder's sink over a `StateSink` (upstream's pass: the same ctx
/// pointer and put_fn, prefill_source.zig:107).
struct SinkPass<'a> {
    sink: &'a mut dyn StateSink,
}

impl<'a> decoder::Sink for SinkPass<'a> {
    fn put(
        &mut self,
        layer: &manifest::Layer,
        row_start: u64,
        rows: u64,
        bytes: &[u8],
    ) -> Result<(), String> {
        self.sink.put(layer, row_start, rows, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::OwnedSource;
    use crate::producer::{self, Entry, Export, Outbox, Table};
    use crate::wire;
    use std::sync::{Arc, Mutex};

    #[test]
    fn only_native_prefixes_are_cacheable_and_a_remote_prefix_leaves_a_local_tail_on_a_chunk_boundary() {
        // upstream prefill_source.zig:114's test
        assert!(cacheable(Provenance::Native) && !cacheable(Provenance::Remote));
        let p = Policy {
            enabled: true,
            min_prefix: 1024,
            chunk: 512,
        };
        assert_eq!(p.upto(2000, 0), Some(1536));
        assert_eq!(p.upto(2048, 0), Some(1536));
        assert_eq!(p.upto(2049, 0), Some(2048));
        assert_eq!(p.upto(1000, 0), None);
        assert_eq!(p.upto(2000, 1536), None);
        assert_eq!(Policy::default().upto(4096, 0), None);
    }

    /// A client walking the producer's responder in-process (the
    /// decoder tests' pattern; the responder is shared, the trigger
    /// registers the handoff's export at start() time as a real
    /// producer's prefill would).
    struct ResponderClient {
        responder: Arc<Mutex<producer::Responder>>,
        seq: u32,
        last_body: Vec<u8>,
    }

    impl Client for ResponderClient {
        fn call(&mut self, payload: &[u8]) -> Result<Vec<u8>, DecodeError> {
            self.seq += 1;
            self.responder
                .lock()
                .unwrap()
                .handle(self.seq, payload)
                .map_err(|_| DecodeError::Protocol)?;
            let area = &self.responder.lock().unwrap().out.area;
            let header = match wire::unpack(area) {
                wire::Unpacked::Ok(h) => h,
                wire::Unpacked::Bad { .. } => return Err(DecodeError::Protocol),
            };
            let whole: Vec<u8> = area[..wire::HEADER_BYTES + header.nbytes as usize].to_vec();
            self.last_body = whole[wire::HEADER_BYTES..].to_vec();
            Ok(whole)
        }

        fn reply_body(&mut self, _nbytes: usize) -> Vec<u8> {
            self.last_body.clone()
        }
    }

    fn test_export(tokens: Vec<u32>, first_token: u64) -> Export {
        let rows = 4u64;
        let shape = vec![rows, 2, 16, 16];
        let mut bytes = vec![0u8; rows as usize * 2 * 16 * 16 * 2];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i * 7 % 251) as u8;
        }
        Export {
            handoff: [0; 16],
            tokens,
            first_token,
            tokens_per_row: 2,
            layers: vec![manifest::Layer {
                index: 0,
                kind: manifest::Kind::Attention,
                shape,
                dims: vec![
                    manifest::Dim::Block,
                    manifest::Dim::Head,
                    manifest::Dim::Token,
                    manifest::Dim::KvHeadDim,
                ],
                dtype: manifest::Dtype::Bfloat16,
                heads: 2,
                total_heads: 2,
                head_size: 8,
                latent_size: 0,
                rope_size: 0,
            }],
            sources: vec![OwnedSource {
                bytes,
                shape: vec![rows, 2, 16, 16],
                block_dim: 0,
                elem: 2,
                rows: vec![0, 1, 2, 3],
            }],
            frames: Vec::new(),
        }
    }

    /// The trigger registering the handoff's export under the id it is
    /// given (upstream's Trigger hands the id to the producer, whose
    /// prefill creates the entry).
    struct FakeTrigger {
        responder: Arc<Mutex<producer::Responder>>,
        pending: Option<Export>,
        fail: bool,
        started: Vec<([u8; 16], Vec<u32>)>,
    }

    impl Trigger for FakeTrigger {
        fn start(&mut self, handoff: [u8; 16], tokens: &[u32]) -> Result<(), String> {
            if self.fail {
                return Err("the link is down".to_string());
            }
            let mut e = self.pending.take().expect("the pending export");
            e.handoff = handoff;
            e.tokens = tokens.to_vec();
            self.responder.lock().unwrap().table.add(
                handoff,
                "req-1",
                Entry::Ready(Arc::new(Mutex::new(e))),
            );
            self.started.push((handoff, tokens.to_vec()));
            Ok(())
        }
    }

    #[derive(Default)]
    struct FakeStateSink {
        puts: Vec<(u32, u64, u64)>,
        committed: Option<(u64, Provenance)>,
        aborted: usize,
    }

    impl StateSink for FakeStateSink {
        fn put(
            &mut self,
            layer: &manifest::Layer,
            row_start: u64,
            rows: u64,
            _bytes: &[u8],
        ) -> Result<(), String> {
            self.puts.push((layer.index, row_start, rows));
            Ok(())
        }

        fn commit(&mut self, upto: u64, provenance: Provenance) {
            self.committed = Some((upto, provenance));
        }

        fn abort(&mut self) {
            self.aborted += 1;
        }
    }

    #[test]
    fn the_remote_source_offers_a_whole_chunk_and_pulls_it_into_the_sink() {
        // the walk over the producer's responder: offer, the trigger's
        // id, the pull into the sink, the commit, busy cleared
        let responder = Arc::new(Mutex::new(producer::Responder::new(
            Table::new(60_000_000_000, Box::new(|| 0)),
            Outbox::new(8192, |_seq, _len| Ok(())),
            "org/model",
        )));
        let mut client: Box<dyn Client> = Box::new(ResponderClient {
            responder: responder.clone(),
            seq: 0,
            last_body: Vec::new(),
        });
        let mut trigger = FakeTrigger {
            responder: responder.clone(),
            pending: Some(test_export(vec![11, 22, 33], 0)),
            fail: false,
            started: Vec::new(),
        };
        let mut remote = Remote::new(
            Policy {
                enabled: true,
                min_prefix: 2,
                chunk: 3,
            },
            client.as_mut(),
            &mut trigger,
            "org/model",
        );
        let prompt = [11u32, 22, 33, 44, 55];
        let mut sink = FakeStateSink::default();
        {
            let o = remote.offer(&prompt, 0).expect("the offer lands");
            assert_eq!(o.upto, 3);
            assert_eq!(o.provenance, Provenance::Remote);
            remote.fill(&prompt, o, &mut sink).unwrap();
            // busy cleared: the next offer lands
            assert!(remote.offer(&prompt, 0).is_some());
        }
        assert_eq!(trigger.started.len(), 1);
        assert_eq!(trigger.started[0].1, vec![11, 22, 33]);
        // the handoff id: 8 entropy bytes, then the counter little-endian
        assert_eq!(&trigger.started[0].0[8..16], &1u64.to_le_bytes());
        assert_eq!(sink.committed, Some((3, Provenance::Remote)));
        assert!(!sink.puts.is_empty());
        assert_eq!(sink.aborted, 0);
    }

    #[test]
    fn a_trigger_failure_aborts_the_sink_and_clears_busy() {
        let responder = Arc::new(Mutex::new(producer::Responder::new(
            Table::new(60_000_000_000, Box::new(|| 0)),
            Outbox::new(8192, |_seq, _len| Ok(())),
            "org/model",
        )));
        let mut client: Box<dyn Client> = Box::new(ResponderClient {
            responder: responder.clone(),
            seq: 0,
            last_body: Vec::new(),
        });
        let mut trigger = FakeTrigger {
            responder,
            pending: None,
            fail: true,
            started: Vec::new(),
        };
        let mut remote = Remote::new(
            Policy {
                enabled: true,
                min_prefix: 2,
                chunk: 3,
            },
            client.as_mut(),
            &mut trigger,
            "org/model",
        );
        let prompt = [11u32, 22, 33, 44, 55];
        let mut sink = FakeStateSink::default();
        {
            let o = remote.offer(&prompt, 0).unwrap();
            let err = remote.fill(&prompt, o, &mut sink).unwrap_err();
            assert!(matches!(err, PrefillError::Trigger(_)));
            // busy cleared: the next offer lands
            assert!(remote.offer(&prompt, 0).is_some());
        }
        // upstream's contract: on error the sink is aborted and nothing
        // is kept (prefill_source.zig:60-63)
        assert_eq!(sink.aborted, 1);
        assert!(sink.committed.is_none());
    }

    #[test]
    fn a_producer_drawn_first_token_refuses_the_prefix() {
        // the exactness contract: a remote prefix whose producer drew a
        // token is not the prompt's plain prefix (prefill_source.zig:109).
        // first_token 2 with block_size 2 passes the open's row-alignment
        // gate — the fill still refuses it.
        let responder = Arc::new(Mutex::new(producer::Responder::new(
            Table::new(60_000_000_000, Box::new(|| 0)),
            Outbox::new(8192, |_seq, _len| Ok(())),
            "org/model",
        )));
        let mut client: Box<dyn Client> = Box::new(ResponderClient {
            responder: responder.clone(),
            seq: 0,
            last_body: Vec::new(),
        });
        let mut trigger = FakeTrigger {
            responder: responder.clone(),
            pending: Some(test_export(vec![11, 22, 33], 2)),
            fail: false,
            started: Vec::new(),
        };
        let mut remote = Remote::new(
            Policy {
                enabled: true,
                min_prefix: 2,
                chunk: 3,
            },
            client.as_mut(),
            &mut trigger,
            "org/model",
        );
        let prompt = [11u32, 22, 33, 44, 55];
        let mut sink = FakeStateSink::default();
        {
            let o = remote.offer(&prompt, 0).unwrap();
            assert_eq!(
                remote.fill(&prompt, o, &mut sink).unwrap_err(),
                PrefillError::PartialPrefix
            );
        }
        assert_eq!(sink.aborted, 1);
        assert!(sink.committed.is_none());
    }

    #[test]
    fn a_poisoned_client_leaves_the_whole_prompt_to_the_backend() {
        struct Poisoned;
        impl Client for Poisoned {
            fn call(&mut self, _payload: &[u8]) -> Result<Vec<u8>, DecodeError> {
                Err(DecodeError::Protocol)
            }

            fn reply_body(&mut self, _nbytes: usize) -> Vec<u8> {
                Vec::new()
            }

            fn poisoned(&self) -> bool {
                true
            }
        }
        let mut client: Box<dyn Client> = Box::new(Poisoned);
        let responder = Arc::new(Mutex::new(producer::Responder::new(
            Table::new(60_000_000_000, Box::new(|| 0)),
            Outbox::new(8192, |_seq, _len| Ok(())),
            "org/model",
        )));
        let mut trigger = FakeTrigger {
            responder,
            pending: None,
            fail: false,
            started: Vec::new(),
        };
        let mut remote =
            Remote::new(Policy::default(), client.as_mut(), &mut trigger, "org/model");
        let prompt = [11u32, 22, 33];
        assert!(remote.offer(&prompt, 0).is_none());
        drop(remote);
        // an unopened handoff never reaches the trigger
        assert!(trigger.started.is_empty());
    }
}
