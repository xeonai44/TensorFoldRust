//! KV group byte-sizing and load-report walks, mirroring the remaining walks
//! of `zig/src/core/kv_groups_test.zig` (107 lines, 9 walks).
//!
//! Three upstream walks (rows/state padding, group splitting and the basic
//! report line) are already mirrored inline in `kv_groups.rs`; the six here
//! cover the rest. Test-only; no production edits.

use crate::kv_groups::{self as groups, Fit, Group, Kind};
use crate::kv_pool::{self as kv, Budget, Layout};

/// Gemma 4's pages: 256 rows of each global layer; a sliding row `times` a
/// global one. Mirrors `kv_groups_test.zig:27`.
fn gemma(times: u64) -> Layout {
    let row = 2 * 4 * 512 * 2;
    let mut l = Layout::of_rows(
        Group {
            kind: Kind::Full,
            row,
            layers: 10,
        },
        256,
        1 << 30,
        0,
    );
    l.window = Some(Group {
        kind: Kind::Window,
        row: times * row,
        layers: 50,
    });
    l
}

/// Mirrors `kv_groups_test.zig:34` test "sliding rows 2x and 4x a global row
/// fill a layer's page with half and a quarter the rows, no padding".
#[test]
fn sliding_rows_fill_a_layers_page_with_half_and_a_quarter_the_rows() {
    let s2 = gemma(2).shape();
    assert_eq!(
        groups::rows(s2.window.unwrap().row, s2.layer_page()),
        Fit {
            rows: 128,
            pages: 1,
            pad: 0
        }
    );
    let s4 = gemma(4).shape();
    assert_eq!(
        groups::rows(s4.window.unwrap().row, s4.layer_page()),
        Fit {
            rows: 64,
            pages: 1,
            pad: 0
        }
    );
    assert_eq!(
        groups::rows(s2.full.row, s2.layer_page()),
        Fit {
            rows: 256,
            pages: 1,
            pad: 0
        }
    );
}

/// Today's layouts written by hand, each family's form: token bytes over every
/// layer, one group (`kv_groups_test.zig:44`).
const TODAY: [Layout; 4] = [
    Layout {
        fixed_bytes: 1 << 30,
        token_bytes: 10 * 8192,
        page_tokens: 256,
        snap_bytes: 0,
        run_bytes: 0,
        full_layers: 0,
        window: None,
    },
    Layout {
        fixed_bytes: 180 << 20,
        token_bytes: 13_056,
        page_tokens: 512,
        snap_bytes: 0,
        run_bytes: 0,
        full_layers: 0,
        window: None,
    },
    Layout {
        fixed_bytes: 64 << 20,
        token_bytes: 20_480,
        page_tokens: 256,
        snap_bytes: 48 << 20,
        run_bytes: 51 << 20,
        full_layers: 0,
        window: None,
    },
    Layout {
        fixed_bytes: 0,
        token_bytes: 1,
        page_tokens: 4,
        snap_bytes: 0,
        run_bytes: 3,
        full_layers: 0,
        window: None,
    },
];

/// Mirrors `kv_groups_test.zig:50` test "one group sized by bytes a row is
/// today's layout: the same pages, runs, needs and plans".
#[test]
fn one_group_sized_by_bytes_a_row_is_todays_layout() {
    let by_rows = Layout::of_rows(
        Group {
            kind: Kind::Full,
            row: 8192,
            layers: 10,
        },
        256,
        1 << 30,
        0,
    );
    assert_eq!(TODAY[0].page_bytes(), by_rows.page_bytes());
    assert_eq!(TODAY[0].token_bytes, by_rows.group().bytes());
    for l in TODAY {
        assert_eq!(l.token_bytes, l.group().bytes());
        assert_eq!(
            (l.run_bytes + l.page_bytes() - 1) / l.page_bytes(),
            l.run_pages() as u64
        );
        for n in [0u64, 1, 255, 256, 8191, 70_000] {
            assert_eq!(l.pages(n) + l.run_pages(), l.need(n, 0, 0));
        }
    }
    for run in [0u64, 1, 4096, 4097, 1 << 20] {
        let mut l = TODAY[2];
        l.run_bytes = run;
        assert_eq!(
            (run + l.page_bytes() - 1) / l.page_bytes(),
            l.run_pages() as u64
        );
    }
    let b = Budget {
        room: 40 << 30,
        engine: 2 << 30,
        lanes: 4,
        cache: 4 << 30,
        window: 8192,
        ..Budget::default()
    };
    assert_eq!(
        kv::plan(&TODAY[0], &b).unwrap(),
        kv::plan(&by_rows, &b).unwrap()
    );
}

/// Mirrors `kv_groups_test.zig:68` test "the load report shows a Qwen state
/// run's pages and padding at 256-row pages".
#[test]
fn the_load_report_shows_a_qwen_state_runs_pages_and_padding() {
    let shown = groups::line(&TODAY[2].shape());
    let want = "KV page groups: one page 5.00 MiB, 256 rows of the full group; full: layers not named, 20.00 KiB a token, \
256 rows a page, 0 B padding (0.0 %); state run, in the pool: 51.00 MiB on 11 pages, 4.00 MiB padding \
(7.3 %); snapshot, outside the pool: 48.00 MiB on 10 pages, 2.00 MiB padding (4.0 %)";
    assert_eq!(want, shown);
}

/// Mirrors `kv_groups_test.zig:78` test "a family that doesn't name its layers
/// shows bytes a token, never one layer; one named layer shows as one".
#[test]
fn a_family_that_doesnt_name_its_layers_shows_bytes_a_token() {
    for l in TODAY {
        assert!(!l.shape().named);
        let shown = groups::line(&l.shape());
        assert!(shown.contains("layers not named") && !shown.contains(" x "));
    }
    let one = Layout::of_rows(
        Group {
            kind: Kind::Full,
            row: 7168,
            layers: 1,
        },
        512,
        0,
        0,
    );
    let want = "KV page groups: one page 3.50 MiB, 512 rows of the full group; full: 1 layer x 7.00 KiB a row, \
512 rows a layer's page, 0 B padding (0.0 %)";
    assert_eq!(want, groups::line(&one.shape()));
}

/// Mirrors `kv_groups_test.zig:92` test "the load report shows a window outside
/// the pool by its bytes a row against a full row".
#[test]
fn the_load_report_shows_a_window_outside_the_pool() {
    let shown = groups::line(&gemma(2).shape());
    let want = "KV page groups: one page 20.00 MiB, 256 rows of the full group; full: 10 layers x 8.00 KiB a row, \
256 rows a layer's page, 0 B padding (0.0 %); window, outside the pool: 50 layers x 16.00 KiB a row \
(2.00x a full row), 128 rows a layer's page, 0 B padding (0.0 %)";
    assert_eq!(want, shown);
}

/// Mirrors `kv_groups_test.zig:102` test "an uneven window row leaves its
/// padding in each layer's page".
#[test]
fn an_uneven_window_row_leaves_its_padding_in_each_layers_page() {
    let mut l = gemma(2);
    l.window = Some(Group {
        kind: Kind::Window,
        row: 3000,
        layers: 2,
    });
    let s = l.shape();
    assert_eq!(
        groups::rows(3000, s.layer_page()),
        Fit {
            rows: 699,
            pages: 1,
            pad: 2_097_152 - 699 * 3000
        }
    );
}
