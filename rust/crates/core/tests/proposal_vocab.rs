//! Proposal vocabulary: immutable ids, identity binding and coverage
//! (proposal_vocab.zig).
//!
//! Port of `zig/src/core/proposal_vocab_test.zig` (161 lines). The
//! allocation-failure walk is not portable (Rust aborts on OOM).

use tensorfold_core::proposal_vocab as p;
use tensorfold_core::proposal_vocab::Binding;

const FIXTURE: &[u8] = include_bytes!("../fixtures/proposal/proposal-vocab.json");
const BAD: &[u8] = include_bytes!("../fixtures/proposal/proposal-vocab-bad.json");
const RESPONSES: &[u8] = include_bytes!("../fixtures/proposal/proposal-vocab-responses.json");

/// A binding at revision r1 (proposal_vocab_test.zig:5).
fn bind(name: &str, hash: &str) -> Binding {
    Binding {
        name: name.to_owned(),
        revision: "r1".to_owned(),
        sha256: hash.to_owned(),
    }
}

/// The identity the fixture declares (proposal_vocab_test.zig:8).
fn expected() -> p::Identity {
    p::Identity {
        target: bind(
            "synthetic-target",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        ),
        drafter: bind(
            "synthetic-drafter",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        ),
        head: bind(
            "proposal-head",
            "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
        ),
        tokenizer: bind(
            "synthetic-tokenizer",
            "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
        ),
        recipe: bind(
            "synthetic-recipe",
            "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        ),
        vocab: 11,
        hidden: 8,
        format: "bf16".to_owned(),
        group: 0,
        scale_recipe: "none".to_owned(),
    }
}

/// The fixture with one unique substring replaced (proposal_vocab_test.zig:20).
fn changed(from: &str, to: &str) -> Vec<u8> {
    let text = std::str::from_utf8(FIXTURE).unwrap();
    assert_eq!(text.matches(from).count(), 1, "{from}");
    text.replace(from, to).into_bytes()
}

/// Any refusal (proposal_vocab_test.zig:24).
fn refuses(bytes: &[u8]) {
    assert!(p::load(bytes, &expected(), &[0]).is_err());
}

/// One named identity binding, mutably.
fn binding_mut<'a>(i: &'a mut p::Identity, field: &str) -> &'a mut Binding {
    match field {
        "target" => &mut i.target,
        "drafter" => &mut i.drafter,
        "head" => &mut i.head,
        "tokenizer" => &mut i.tokenizer,
        "recipe" => &mut i.recipe,
        _ => unreachable!(),
    }
}

/// Upstream: `proposal_vocab_test.zig:32  test "proposal vocabulary: owned
/// immutable IDs survive input destruction and map every logical column"`.
#[test]
fn owned_immutable_ids_survive_input_destruction_and_map_every_logical_column() {
    let mut input = FIXTURE.to_vec();
    let a = p::load(&input, &expected(), &[0]).unwrap();
    input.fill(b'?');
    assert_eq!(a.ids(), [0, 3, 7]);
    assert_eq!(a.identity().tokenizer.name, "synthetic-tokenizer");
    for (n, id) in a.ids().iter().enumerate() {
        assert_eq!(a.global(n), Some(*id));
        assert_eq!(a.column(*id), Some(n));
    }
    assert_eq!(a.column(2), None);
    assert_eq!(a.count_covered(&[0, 7, 2, 3, 10]), 3);
    assert_eq!(a.count_covered(&[]), 0);
}

/// Upstream: `proposal_vocab_test.zig:49  test "proposal vocabulary:
/// non-tiled IDs never turn padding or a padded winner into a token"`.
#[test]
fn non_tiled_ids_never_turn_padding_into_a_token() {
    let a = p::load(FIXTURE, &expected(), &[0]).unwrap();
    assert_eq!(a.physical_count(64).unwrap(), 64);
    assert_eq!(a.physical_count(1).unwrap(), 3);
    for column in 3..64 {
        assert_eq!(a.global(column), None);
    }
    assert_eq!(a.global(63), None);
    assert_eq!(a.physical_count(0), Err(p::Error::InvalidTile));
    assert_eq!(a.physical_count(u32::MAX).unwrap(), u32::MAX);
}

/// Upstream: `proposal_vocab_test.zig:60  test "proposal vocabulary: same
/// vocabulary size cannot substitute any checkpoint tokenizer head or
/// recipe"`.
#[test]
fn same_vocabulary_size_cannot_substitute_any_component() {
    for field in ["target", "drafter", "head", "tokenizer", "recipe"] {
        let mut other = expected();
        binding_mut(&mut other, field).sha256 = "1".repeat(64);
        assert_eq!(
            p::load(FIXTURE, &other, &[0]).err(),
            Some(p::Error::IdentityMismatch)
        );
        let mut other = expected();
        binding_mut(&mut other, field).revision = "stale".to_owned();
        assert_eq!(
            p::load(FIXTURE, &other, &[0]).err(),
            Some(p::Error::IdentityMismatch)
        );
    }
    let mut other = expected();
    other.hidden = 9;
    assert_eq!(
        p::load(FIXTURE, &other, &[0]).err(),
        Some(p::Error::IdentityMismatch)
    );
    let mut other = expected();
    other.format = "affine4".to_owned();
    assert_eq!(
        p::load(FIXTURE, &other, &[0]).err(),
        Some(p::Error::IdentityMismatch)
    );
    let mut other = expected();
    other.group = 64;
    assert_eq!(
        p::load(FIXTURE, &other, &[0]).err(),
        Some(p::Error::IdentityMismatch)
    );
    let mut other = expected();
    other.scale_recipe = "different-scales".to_owned();
    assert_eq!(
        p::load(FIXTURE, &other, &[0]).err(),
        Some(p::Error::IdentityMismatch)
    );
}

/// Upstream: `proposal_vocab_test.zig:83  test "proposal vocabulary:
/// malformed stale duplicate empty fractional string and out-of-range
/// artifacts refuse"`.
#[test]
fn malformed_stale_duplicate_empty_fractional_string_and_out_of_range_refuse() {
    for (from, to) in [
        ("\"version\": 1", "\"version\": 2"),
        ("\"version\": 1", "\"version\": 1, \"unknown\": true"),
        ("\"version\": 1", "\"version\": 1, \"version\": 1"),
        ("\"version\": 1", "\"version\": \"1\""),
        ("\"version\": 1", "\"version\": 1.0"),
        ("\"candidate_size\": 3", "\"candidate_size\": 4"),
        ("    3,", "    3.0,"),
        ("    3,", "    \"3\","),
        ("    3,", "    true,"),
        ("    3,", "    -1,"),
        ("    3,", "    0,"),
        ("    3,", "    8,"),
        ("    7\n", "    11\n"),
        ("    7\n", "    4294967296\n"),
        ("    0,\n    3,\n    7\n", ""),
        ("\"policy_version\": 1", "\"policy_version\": 2"),
    ] {
        refuses(&changed(from, to));
    }
    refuses(&FIXTURE[..FIXTURE.len() - 4]);
    assert_eq!(
        p::load(b"", &expected(), &[0]).err(),
        Some(p::Error::ArtifactSize)
    );
}

/// Upstream: `proposal_vocab_test.zig:110  test "proposal vocabulary: ID
/// checksums mandatory controls and provenance cannot silently drift"`.
#[test]
fn id_checksums_mandatory_controls_and_provenance_cannot_drift() {
    let bad = changed("    3,", "    2,");
    assert_eq!(
        p::load(&bad, &expected(), &[0]).err(),
        Some(p::Error::ChecksumMismatch)
    );
    assert_eq!(
        p::load(FIXTURE, &expected(), &[0, 1]).err(),
        Some(p::Error::MandatoryMismatch)
    );
    let missing = changed("    0,\n    3,", "    1,\n    3,");
    assert_eq!(
        p::load(&missing, &expected(), &[0]).err(),
        Some(p::Error::MandatoryMissing)
    );
    let source = changed(
        "\"mandatory_source\": \"synthetic-recipe\"",
        "\"mandatory_source\": \"other\"",
    );
    assert_eq!(
        p::load(&source, &expected(), &[0]).err(),
        Some(p::Error::InvalidProvenance)
    );
}

/// Upstream: `proposal_vocab_test.zig:123  test "proposal vocabulary: split
/// bucket coverage is complete checked integer evidence"`.
#[test]
fn split_bucket_coverage_is_complete_checked_integer_evidence() {
    for (from, to) in [
        ("\"bucket\": \"toy\"", "\"bucket\": \"*\""),
        ("\"covered\": 3", "\"covered\": 5"),
        ("\"tokens\": 4", "\"tokens\": 0"),
        ("\"tokens\": 4", "\"tokens\": 4.0"),
        ("\"split\": \"heldout\"", "\"split\": \"calibration\""),
    ] {
        // upstream replaces every occurrence here (no uniqueness assert)
        let text = std::str::from_utf8(FIXTURE).unwrap();
        refuses(text.replace(from, to).as_bytes());
    }
}

/// Upstream: `proposal_vocab_test.zig:146  test "proposal vocabulary: planted
/// same-size wrong-tokenizer artifact refuses before use"`.
#[test]
fn planted_same_size_wrong_tokenizer_artifact_refuses_before_use() {
    assert_eq!(
        p::load(BAD, &expected(), &[0]).err(),
        Some(p::Error::IdentityMismatch)
    );
}

/// Upstream: `proposal_vocab_test.zig:154  test "proposal vocabulary: offline
/// response artifact shares the parser ID hash and split coverage contract"`.
#[test]
fn offline_response_artifact_shares_the_parser_contract() {
    let a = p::load(RESPONSES, &expected(), &[0]).unwrap();
    assert_eq!(a.ids(), [0, 3, 7]);
    assert_eq!(a.document.coverage[4].covered, 0);
    assert_eq!(a.document.coverage[4].tokens, 4);
    assert_eq!(a.physical_count(64).unwrap(), 64);
}
