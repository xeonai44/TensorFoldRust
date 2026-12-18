//! Groups sized by bytes: rows a page, state pages and padding, one group ==
//! today's layout, the load report.
//!
//! Port of `zig/src/core/kv_groups_test.zig` (107 lines). The arena is a
//! `String` buffer here, since `groups::line` owns its text.

use tensorfold_core::kv_groups::{self as groups, Fit, Group, Kind};
use tensorfold_core::kv_pool::{self as kv, Budget, Layout};

/// Upstream: `kv_groups_test.zig:7  test "a page holds whole rows of a group,
/// and the tail past them is its padding"`.
#[test]
fn a_page_holds_whole_rows_of_a_group_and_the_tail_past_them_is_its_padding() {
    assert_eq!(
        groups::rows(300, 1000),
        Fit {
            rows: 3,
            pages: 1,
            pad: 100
        }
    );
    assert_eq!(
        groups::rows(250, 1000),
        Fit {
            rows: 4,
            pages: 1,
            pad: 0
        }
    );
    assert_eq!(
        groups::rows(1001, 1000),
        Fit {
            rows: 0,
            pages: 1,
            pad: 1000
        }
    );
}

/// Upstream: `kv_groups_test.zig:13  test "a state takes whole pages, the last
/// one's tail padding"`.
#[test]
fn a_state_takes_whole_pages_and_the_last_ones_tail_padding() {
    assert_eq!(
        groups::state(2500, 1000),
        Fit {
            rows: 0,
            pages: 3,
            pad: 500
        }
    );
    assert_eq!(
        groups::state(2000, 1000),
        Fit {
            rows: 0,
            pages: 2,
            pad: 0
        }
    );
    assert_eq!(
        groups::state(1, 1000),
        Fit {
            rows: 0,
            pages: 1,
            pad: 999
        }
    );
    assert_eq!(
        groups::state(0, 1000),
        Fit {
            rows: 0,
            pages: 0,
            pad: 0
        }
    );
}

/// Upstream: `kv_groups_test.zig:20  test "a group splits its bytes a row over
/// its layers only when they divide evenly"`.
#[test]
fn a_group_splits_its_bytes_a_row_over_its_layers_only_when_they_divide_evenly() {
    assert_eq!(
        Group::split(Kind::Window, 50 * 16384, 50),
        Some(Group {
            kind: Kind::Window,
            row: 16384,
            layers: 50
        })
    );
    assert_eq!(Group::split(Kind::Window, 50 * 16384 + 1, 50), None);
    assert_eq!(Group::split(Kind::Window, 0, 0), None);
}

/// Gemma 4's pages: 256 rows of each global layer; a sliding row `times` a
/// global one.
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

/// Upstream: `kv_groups_test.zig:34  test "sliding rows 2x and 4x a global row
/// fill a layer's page with half and a quarter the rows, no padding"`.
#[test]
fn sliding_rows_at_2x_and_4x_fill_a_layers_page_with_half_and_a_quarter_the_rows() {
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

/// Today's layouts written by hand, each family's form: token bytes over
/// every layer, one group.
fn today() -> [Layout; 4] {
    [
        Layout {
            fixed_bytes: 1 << 30,
            token_bytes: 10 * 8192,
            page_tokens: 256,
            ..Layout::default()
        },
        Layout {
            fixed_bytes: 180 << 20,
            token_bytes: 13_056,
            page_tokens: 512,
            ..Layout::default()
        },
        Layout {
            fixed_bytes: 64 << 20,
            token_bytes: 20_480,
            page_tokens: 256,
            snap_bytes: 48 << 20,
            run_bytes: 51 << 20,
            ..Layout::default()
        },
        Layout {
            fixed_bytes: 0,
            token_bytes: 1,
            page_tokens: 4,
            run_bytes: 3,
            ..Layout::default()
        },
    ]
}

/// Upstream: `kv_groups_test.zig:50  test "one group sized by bytes a row is
/// today's layout: the same pages, runs, needs and plans"`.
#[test]
fn one_group_sized_by_bytes_a_row_is_todays_layout() {
    let today = today();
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
    assert_eq!(today[0].page_bytes(), by_rows.page_bytes());
    assert_eq!(today[0].token_bytes, by_rows.group().bytes());
    for l in &today {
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
        let mut l = today[2];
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
        kv::plan(&today[0], &b).unwrap(),
        kv::plan(&by_rows, &b).unwrap()
    );
}

/// Upstream: `kv_groups_test.zig:68  test "the load report shows a Qwen state
/// run's pages and padding at 256-row pages"`.
#[test]
fn the_load_report_shows_a_qwen_state_runs_pages_and_padding() {
    let shown = groups::line(&today()[2].shape());
    let want = "KV page groups: one page 5.00 MiB, 256 rows of the full group; full: layers not named, 20.00 KiB a token, \
256 rows a page, 0 B padding (0.0 %); state run, in the pool: 51.00 MiB on 11 pages, 4.00 MiB padding \
(7.3 %); snapshot, outside the pool: 48.00 MiB on 10 pages, 2.00 MiB padding (4.0 %)";
    assert_eq!(want, shown);
}

/// Upstream: `kv_groups_test.zig:78  test "a family that doesn't name its
/// layers shows bytes a token, never one layer; one named layer shows as one"`.
#[test]
fn a_family_that_doesnt_name_its_layers_shows_bytes_a_token_and_one_named_layer_shows_as_one() {
    for l in today() {
        assert!(!l.shape().named);
        let shown = groups::line(&l.shape());
        assert!(
            shown.contains("layers not named") && !shown.contains(" x "),
            "{shown}"
        );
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

/// Upstream: `kv_groups_test.zig:92  test "the load report shows a window
/// outside the pool by its bytes a row against a full row"`.
#[test]
fn the_load_report_shows_a_window_outside_the_pool_by_its_bytes_a_row() {
    let shown = groups::line(&gemma(2).shape());
    let want = "KV page groups: one page 20.00 MiB, 256 rows of the full group; full: 10 layers x 8.00 KiB a row, \
256 rows a layer's page, 0 B padding (0.0 %); window, outside the pool: 50 layers x 16.00 KiB a row \
(2.00x a full row), 128 rows a layer's page, 0 B padding (0.0 %)";
    assert_eq!(want, shown);
}

/// Upstream: `kv_groups_test.zig:102  test "an uneven window row leaves its
/// padding in each layer's page"`.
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
