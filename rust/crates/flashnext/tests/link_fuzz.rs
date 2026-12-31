//! Every peer-frame decoder on mutants of a valid frame: prefixes, byte flips
//! and fields at their most, under a bounded deterministic walk.
//!
//! Port of `zig/src/link_fuzz_test.zig` (147 lines; both walks `:106`, `:135`
//! mirrored). Labelled adaptations: Zig runs each decoder in an arena under
//! `Cap = 1 << 20` and treats `OverAllocated` as a test failure; Rust's owned
//! `Vec` decoders have no fallible allocator cap (every seed here is a few
//! hundred bytes and every loop bounded), so the cap wrapper is omitted and
//! allocation failure would abort as elsewhere in the workspace. The seed
//! frames and mutations are fixed (no PRNG upstream), so the walk is
//! deterministic and yields the same mutant count (> 2000).

use tensorfold_cluster::{canon, exchange, round};
use tensorfold_fabric::{decoder, manifest, packet, stage_frame, wire};
use tensorfold_flashnext::cuda_rank_wire::{self as rank_wire};

/// The decoders, each over one candidate frame; an allocating one returns
/// whether it decoded (a refusal is false, never a panic).
#[derive(Clone, Copy)]
enum Decoder {
    Wire,
    Packet,
    Stage,
    RankWire,
    Round,
    Manifest,
    /// an exchange message beside a fixed one, decoded and then reduced, as
    /// `allReduce` does
    Parts,
    /// the same with the fixed message fuzzed instead, so both sides of the
    /// exchange are reached
    PartsB,
    /// a KV handoff DATA header unpacked, then checked against its layer
    Frames,
}

/// One exchange part of 2 floats a message: count, `[begin, end)`, data; the
/// fixed second half of 4 units (upstream `link_fuzz_test.zig:65`).
fn part_msg(begin: u32, end: u32) -> [u8; 20] {
    let mut m = [0u8; 20];
    m[0..4].copy_from_slice(&1u32.to_le_bytes());
    m[4..8].copy_from_slice(&begin.to_le_bytes());
    m[8..12].copy_from_slice(&end.to_le_bytes());
    m
}

fn run(d: Decoder, b: &[u8]) -> bool {
    match d {
        Decoder::Wire => matches!(wire::unpack(b), wire::Unpacked::Ok(_)),
        Decoder::Packet => b.len() == packet::HEADER_BYTES && packet::Frame::decode(b, 16).is_ok(),
        Decoder::Stage => {
            if b.len() != stage_frame::SIZE {
                return false;
            }
            let raw: &[u8; stage_frame::SIZE] = b.try_into().expect("32 bytes");
            stage_frame::decode(raw, 1 << 20).is_ok()
        }
        Decoder::RankWire => {
            if b.len() != 40 {
                return false;
            }
            let raw: &[u8; 40] = b.try_into().expect("40 bytes");
            rank_wire::Header::decode(raw).is_ok()
        }
        Decoder::Round => round::decode(b).is_ok(),
        Decoder::Manifest => manifest::parse(b).is_ok(),
        Decoder::Parts => {
            let part_b = part_msg(2, 4);
            let got = [b.to_vec(), part_b.to_vec()];
            match exchange::decode_parts(&got, 2, 4) {
                Ok(decoded) => {
                    let parts: Vec<canon::Part<'_>> = decoded
                        .iter()
                        .map(|(range, data)| canon::Part {
                            range: *range,
                            data,
                        })
                        .collect();
                    let mut out = [0f32; 2];
                    canon::reduce(4, &parts, &mut out);
                    true
                }
                Err(_) => false,
            }
        }
        Decoder::PartsB => {
            let part_a = part_msg(0, 2);
            let got = [part_a.to_vec(), b.to_vec()];
            match exchange::decode_parts(&got, 2, 4) {
                Ok(decoded) => {
                    let parts: Vec<canon::Part<'_>> = decoded
                        .iter()
                        .map(|(range, data)| canon::Part {
                            range: *range,
                            data,
                        })
                        .collect();
                    let mut out = [0f32; 2];
                    canon::reduce(4, &parts, &mut out);
                    true
                }
                Err(_) => false,
            }
        }
        Decoder::Frames => match wire::unpack(b) {
            wire::Unpacked::Ok(h) => decoder::frame_fits(&frame_layer(), 2, &h),
            wire::Unpacked::Bad { .. } => false,
        },
    }
}

/// A layer of 4 rows of 16 bytes: the handoff seed's frame carries rows 2..4
/// of it (upstream `link_fuzz_test.zig:76`).
fn frame_layer() -> manifest::Layer {
    manifest::Layer {
        index: 0,
        kind: manifest::Kind::Attention,
        shape: vec![4, 8],
        dims: vec![manifest::Dim::Block, manifest::Dim::HeadDim],
        dtype: manifest::Dtype::Bfloat16,
        heads: 0,
        total_heads: 0,
        head_size: 0,
        latent_size: 0,
        rope_size: 0,
    }
}

/// Every mutant of `seed` through `d`: prefixes, bytes at 0x00, 0xFF and
/// flipped, aligned 4- and 8-byte fields at most (upstream
/// `link_fuzz_test.zig:79`).
fn fuzz(d: Decoder, seed: &[u8]) -> usize {
    assert!(run(d, seed), "the valid frame is accepted");
    let mut b = seed.to_vec();
    let mut n: usize = 0;
    for len in 0..seed.len() {
        let _ = run(d, &seed[..len]);
        n += 1;
    }
    for i in 0..seed.len() {
        for v in [0u8, 0xff, seed[i] ^ 1] {
            b[i] = v;
            let _ = run(d, &b);
            b[i] = seed[i];
            n += 1;
        }
    }
    for w in [4usize, 8] {
        let mut at: usize = 0;
        while at + w <= seed.len() {
            b[at..at + w].fill(0xff);
            let _ = run(d, &b);
            b[at..at + w].copy_from_slice(&seed[at..at + w]);
            n += 1;
            at += w;
        }
    }
    n
}

#[test]
fn link_fuzz_every_peer_frame_decoder_takes_its_valid_frame_and_survives_every_mutant_within_its_cap()
 {
    // upstream link_fuzz_test.zig:106
    let mut data = vec![3u8; wire::HEADER_BYTES + 8];
    let header = wire::Header {
        kind: wire::Kind::Data,
        handoff: [1; 16],
        frame: 1,
        frames: 2,
        layer: 0,
        flags: 0,
        row_start: 0,
        rows: 1,
        nbytes: 8,
        crc: 0,
    };
    data[..wire::HEADER_BYTES].copy_from_slice(&wire::pack(&header));
    let frame = packet::Frame {
        kind: packet::Kind::BootRows,
        dtype: packet::Dtype::Bf16,
        source: 0,
        destination: 1,
        round: 1,
        rows: 2,
        columns: 4,
        planes: 1,
        credit: 0,
    };
    let rows = stage_frame::encode(stage_frame::Header {
        kind: stage_frame::Kind::Rows,
        round: 1,
        rows: 2,
        bytes: 64,
    });
    let rank_header = rank_wire::Header {
        kind: rank_wire::Kind::Forward,
        sequence: 1,
        object: 2,
        arg: 3,
        bytes: 16,
        flags: 0,
    }
    .encode()
    .expect("rank header");
    let command = round::encode(&round::Command {
        kind: round::Kind::Round,
        number: 3,
        keeps: vec![round::Keep { slot: 1, len: 4 }],
        releases: vec![2],
        rows: vec![round::Row {
            slot: 1,
            token: 5,
            index: 4,
            sample: false,
        }],
    });
    let layers = vec![manifest::Layer {
        index: 0,
        kind: manifest::Kind::Attention,
        shape: vec![2, 2, 8],
        dims: vec![
            manifest::Dim::Block,
            manifest::Dim::Head,
            manifest::Dim::KvHeadDim,
        ],
        dtype: manifest::Dtype::Bfloat16,
        heads: 2,
        total_heads: 2,
        head_size: 8,
        latent_size: 0,
        rope_size: 0,
    }];
    let m = manifest::Manifest {
        handoff: [0xab; 16],
        model: "m".to_string(),
        prompt_tokens: 16,
        first_token: 0,
        token_sha256: wire::token_sha256(&[1]),
        block_size: 16,
        tp_rank: 0,
        tp_size: 1,
        layers,
        frames: 1,
    };
    let mut json = String::new();
    manifest::write(&m, &mut json).expect("manifest write");
    let mut total: usize = 0;
    total += fuzz(Decoder::Wire, &data);
    total += fuzz(Decoder::Packet, &frame.encode(16).expect("packet frame"));
    total += fuzz(Decoder::Stage, &rows);
    total += fuzz(Decoder::RankWire, &rank_header);
    total += fuzz(Decoder::Round, &command);
    total += fuzz(Decoder::Manifest, json.as_bytes());
    // the two checks #5840 added: parts that must tile, and a frame's rows
    // whose sum or product must not wrap
    let part_a = part_msg(0, 2);
    let part_b = part_msg(2, 4);
    total += fuzz(Decoder::Parts, &part_a);
    total += fuzz(Decoder::PartsB, &part_b);
    let mut handoff = vec![5u8; wire::HEADER_BYTES + 32];
    let handoff_header = wire::Header {
        kind: wire::Kind::Data,
        handoff: [1; 16],
        frame: 0,
        frames: 1,
        layer: 0,
        flags: 0,
        row_start: 2,
        rows: 2,
        nbytes: 32,
        crc: 0,
    };
    handoff[..wire::HEADER_BYTES].copy_from_slice(&wire::pack(&handoff_header));
    total += fuzz(Decoder::Frames, &handoff);
    assert!(total > 2000, "mutants walked: {total}");
}

#[test]
fn cluster_exchange_a_part_off_its_own_sizes_boundary_is_refused_one_on_it_is_taken() {
    // upstream link_fuzz_test.zig:135
    // [1, 3) has the right 2-unit size but starts off a 2-unit boundary, so
    // the tree cannot hold it
    let off = part_msg(1, 3);
    let part_b = part_msg(2, 4);
    assert_eq!(
        exchange::decode_parts(&[off.to_vec(), part_b.to_vec()], 2, 4),
        Err(exchange::ExchangeError::Corrupt)
    );
    let part_a = part_msg(0, 2);
    let parts =
        exchange::decode_parts(&[part_a.to_vec(), part_b.to_vec()], 2, 4).expect("decode parts");
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].0, canon::Range { begin: 0, end: 2 });
    assert_eq!(parts[1].0, canon::Range { begin: 2, end: 4 });
}
