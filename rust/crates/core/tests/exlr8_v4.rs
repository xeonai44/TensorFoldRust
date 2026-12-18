//! Specification digests at 4376bd61 cover each codebook and width without
//! using reference loader source.
//!
//! Port of `zig/src/core/exlr8_v4_test.zig` (84 lines). `Trellis` and its
//! `Book` are `exlr8_codebooks`' `Trellis` and `Codebook` here.

use sha2::{Digest, Sha256};

use tensorfold_core::exlr8_codebooks::{Codebook, Trellis};
use tensorfold_core::exlr8_codec::e4m3_from_f32;
use tensorfold_core::exlr8_v4_vectors::{TABLES, TILES};

/// The lowercase hex of the digest.
fn hex(h: Sha256) -> String {
    let mut s = String::with_capacity(64);
    for b in h.finalize() {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Upstream: `exlr8_v4_test.zig:12  test "EXLR8 v4: every specified codebook
/// table matches its full digest"`.
#[test]
fn every_specified_codebook_table_matches_its_full_digest() {
    for case in TABLES {
        let book = Codebook::parse(case.0).unwrap();
        let mut raw = Sha256::new();
        let mut rounded = Sha256::new();
        for state in 0..book.states() {
            for odd in 0..if book.pair() { 2 } else { 1 } {
                raw.update(book.raw(state as u32, odd != 0).to_le_bytes());
                rounded.update([e4m3_from_f32(book.value(state as u32, odd != 0))]);
            }
        }
        assert_eq!(hex(raw), case.1);
        assert_eq!(hex(rounded), case.2);
    }
    for (book, want) in [
        (
            Codebook::Mul1F16,
            "85abd370a7531193db8b9df21a70a0a4dd870464ea74d7f33fff5db3213b929b",
        ),
        (
            Codebook::Pmul1xF16,
            "1371509153e88d27e56616f2aadff81a2c3e3c5043f8fd1829606198cc9cd9a8",
        ),
    ] {
        let mut hash = Sha256::new();
        for state in 0..book.states() {
            for odd in 0..if book.pair() { 2 } else { 1 } {
                hash.update(book.integer(state as u32, odd != 0).to_le_bytes());
            }
        }
        assert_eq!(hex(hash), want);
    }
}

/// Upstream: `exlr8_v4_test.zig:43  test "EXLR8 v4: every published tile
/// digest covers ring states, rounding and placement"`.
#[test]
fn every_published_tile_digest_covers_ring_states_rounding_and_placement() {
    for case in TILES {
        let t = Trellis::init(case.1 as u8, Codebook::parse(case.0).unwrap()).unwrap();
        let mut bytes = [0u8; 192];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (37 * i + 11) as u8;
        }
        let mut values = [0f32; 256];
        t.decode(&bytes[..t.tile_bytes()], &mut values, 16).unwrap();
        let mut hash = Sha256::new();
        for v in values {
            hash.update(v.to_bits().to_le_bytes());
        }
        assert_eq!(&hex(hash)[0..16], case.2);
    }
    for h in [0u8, 1, 3, 11, 12, 13] {
        assert!(Trellis::init(h, Codebook::Mcg).is_err());
    }
    assert!(Trellis::init(12, Codebook::Pmcgx).is_err());
    assert!(Codebook::parse("unknown").is_err());
}

/// Upstream: `exlr8_v4_test.zig:68  test "EXLR8 v4: planted wrong rounding and
/// swapped codebook controls are detected"`.
#[test]
fn planted_wrong_rounding_and_swapped_codebook_controls_are_detected() {
    let mut wrong_rounding: usize = 0;
    let mut wrong_book: usize = 0;
    for state in 0..65536u32 {
        if Codebook::Mcg.value(state, false) != f32::from(Codebook::Mcg.raw(state, false)) {
            wrong_rounding += 1;
        }
        if Codebook::Mcg.value(state, false) != Codebook::Mul1.value(state, false) {
            wrong_book += 1;
        }
    }
    assert!(wrong_rounding > 50000 && wrong_book > 50000);
    assert_eq!(Codebook::Mul1F16.integer(0, false), -510);
    assert_eq!(Codebook::Pmul1xF16.integer(1, false), 242);
    assert_eq!(Codebook::Pmul1xF16.integer(1, true), -104);
}
