//! The startup plan's windows past the engine's own: counted only where the
//! rest past every fixed part holds them.
//!
//! Port of `zig/src/core/kv_pool_band_test.zig` (196 lines, 6 walks). All six
//! walks are mirrored; arithmetic, layouts and pinned plans are byte-identical.

use tensorfold_core::kv_pool::{self as kv, Budget, Layout, Plan};

const MIB: u64 = 1 << 20;

fn layout(fixed_bytes: u64, token_bytes: u64, page_tokens: u32, snap_bytes: u64) -> Layout {
    Layout {
        fixed_bytes,
        token_bytes,
        page_tokens,
        snap_bytes,
        run_bytes: 0,
        full_layers: 0,
        window: None,
    }
}

/// Upstream: `kv_pool_band_test.zig:9  test "a window past the engine's own
/// counts only where the rest past every fixed part holds it: no band of no cache"`.
#[test]
fn a_window_past_the_engines_own_counts_only_where_the_rest_past_every_fixed_part_holds_it_no_band_of_no_cache() {
    let g: u64 = 1 << 30;
    let long: u64 = 1_048_576 + 8;
    let tp3 = layout(291 * MIB, 13_056, 512, 115 * MIB);
    let mut copies = tp3;
    copies.snap_bytes = 0;
    let own3 = tp3.pages(long) as u64 * tp3.page_bytes();
    let mut room = own3 + 2 * (own3 + 291 * MIB);
    while room < 3 * own3 + 7 * 291 * MIB {
        let p = kv::plan(
            &tp3,
            &Budget {
                room,
                engine: 0,
                lanes: 8,
                fixed: true,
                cache: 16 * g,
                snaps: Some(32),
                window: long,
                engine_paged: true,
                slots_only: true,
                ..Budget::default()
            },
        )
        .unwrap();
        assert_eq!(32, p.snaps);
        assert!(p.pages >= 2 * 2049);
        let b = Budget {
            room,
            engine: 0,
            lanes: 8,
            fixed: true,
            cache: 16 * g,
            window: long,
            engine_paged: true,
            ..Budget::default()
        };
        let c = kv::plan(&copies, &b).unwrap();
        assert_eq!(room - 2 * own3 - 7 * 291 * MIB, c.copied);
        assert!(kv::holds(&copies, &Budget { cache: c.copied, ..b }));
        room += 64 * MIB;
    }
    let tp2 = layout(340 * MIB, 13_056, 512, 180 * MIB);
    let short: u64 = 630_000 + 8;
    let own2 = tp2.pages(short) as u64 * tp2.page_bytes();
    room = own2 + (own2 + 340 * MIB);
    while room < 2 * own2 + 3 * 340 * MIB {
        let p = kv::plan(
            &tp2,
            &Budget {
                room,
                engine: 0,
                lanes: 4,
                fixed: true,
                cache: 16 * g,
                snaps: Some(16),
                window: short,
                engine_paged: true,
                slots_only: true,
                ..Budget::default()
            },
        )
        .unwrap();
        assert_eq!(16, p.snaps);
        room += 64 * MIB;
    }
}

/// Upstream: `kv_pool_band_test.zig:37  const Pin`.
struct Pin {
    room: u64,
    plan: Plan,
}

fn plan(lanes: u32, snaps: usize, copied: u64, pages: usize, kept: u64, taken: u64) -> Plan {
    Plan { lanes, snaps, copied, pages, kept, taken }
}

/// Upstream: `kv_pool_band_test.zig:39  fn pinned`.
fn pinned(l: &Layout, b: &Budget, rows: &[Pin]) {
    for r in rows {
        let at = Budget { room: r.room, ..*b };
        assert_eq!(r.plan, kv::plan(l, &at).unwrap());
    }
}

/// Upstream: `kv_pool_band_test.zig:47  test "outside that band the room's count
/// of windows stands: GLM at TP=3 and TP=2, and Gemma 4's layout"`.
#[test]
fn outside_that_band_the_rooms_count_of_windows_stands_glm_at_tp3_and_tp2_and_gemma_4s_layout() {
    let g: u64 = 1 << 30;
    let tp3 = layout(291 * MIB, 13_056, 512, 115 * MIB);
    let share3 = Budget {
        room: 0,
        engine: 0,
        lanes: 8,
        fixed: true,
        cache: 16 * g,
        snaps: Some(32),
        window: 1_048_576 + 8,
        engine_paged: true,
        slots_only: true,
        ..Budget::default()
    };
    pinned(
        &tp3,
        &share3,
        &[
            Pin { room: 37 * g, plan: plan(8, 32, 0, 5046, 6339952640, 6981156864) },
            Pin { room: 38 * g, plan: plan(8, 32, 0, 5207, 7413694464, 5907415040) },
            Pin { room: 38 * g + 3 * g / 4, plan: plan(8, 32, 0, 5327, 8219000832, 5102108672) },
            Pin { room: 44 * g, plan: plan(8, 32, 0, 6170, 159252480, 13161857024) },
        ],
    );
    let mut copies3 = tp3;
    copies3.snap_bytes = 0;
    pinned(
        &copies3,
        &Budget { room: 0, engine: 0, lanes: 8, fixed: true, cache: 16 * g, window: 1_048_576 + 8, engine_paged: true, ..Budget::default() },
        &[
            Pin { room: 37 * g, plan: plan(8, 0, 10198712320, 4098, 0, 6981156864) },
            Pin { room: 38 * g + 3 * g / 4, plan: plan(8, 0, 12077760512, 4098, 0, 5102108672) },
            Pin { room: 40 * g + 3 * g / 8, plan: plan(8, 0, 125698048, 6147, 0, 17054171136) },
            Pin { room: 44 * g, plan: plan(8, 0, 4018012160, 6147, 0, 13161857024) },
        ],
    );
    let tp2 = layout(340 * MIB, 13_056, 512, 180 * MIB);
    let share2 = Budget {
        room: 0,
        engine: 0,
        lanes: 4,
        fixed: true,
        cache: 16 * g,
        snaps: Some(16),
        window: 630_000 + 8,
        engine_paged: true,
        slots_only: true,
        ..Budget::default()
    };
    pinned(
        &tp2,
        &share2,
        &[
            Pin { room: 15 * g, plan: plan(4, 16, 0, 1797, 3767795712, 0) },
            Pin { room: 15 * g + 2 * g / 5, plan: plan(4, 16, 0, 1861, 4197292441, 0) },
            Pin { room: 15 * g + 3 * g / 5, plan: plan(4, 16, 0, 1894, 4412040806, 0) },
            Pin { room: 20 * g, plan: plan(4, 16, 0, 2600, 927727616, 8208777216) },
        ],
    );
    let mut wide2 = share2;
    wide2.window = 1_048_576 + 8;
    pinned(
        &tp2,
        &wide2,
        &[
            Pin { room: 16 * g + 2 * g / 5, plan: plan(4, 14, 0, 2078, 180459929, 0) },
            Pin { room: 16 * g + 7 * g / 10, plan: plan(4, 16, 0, 2070, 125095116, 0) },
            Pin { room: 17 * g + g / 5, plan: plan(4, 16, 0, 2151, 661966028, 0) },
        ],
    );
    let gemma = layout(7_864_384, 2_048, 256, 0);
    pinned(
        &gemma,
        &Budget { room: 0, engine: 0, lanes: 8, cache: 16 * MIB, window: 4096, engine_paged: true, ..Budget::default() },
        &[
            Pin { room: 16 * MIB, plan: plan(1, 0, 8388608, 16, 0, 0) },
            Pin { room: 24 * MIB, plan: plan(2, 0, 524224, 32, 0, 7864320) },
            Pin { room: 32 * MIB, plan: plan(3, 0, 1048448, 32, 0, 7340032) },
            Pin { room: 112 * MIB, plan: plan(8, 0, 3669568, 112, 0, 13107648) },
            Pin { room: 128 * MIB, plan: plan(8, 0, 12058176, 128, 0, 4719040) },
            Pin { room: 160 * MIB, plan: plan(8, 0, 16777216, 128, 0, 0) },
        ],
    );
}

/// Upstream: `kv_pool_band_test.zig:93  test "a --prompt-cache-gib is named for
/// n slots only where asking it keeps them all, else the most the room holds"`.
#[test]
fn a_prompt_cache_gib_is_named_for_n_slots_only_where_asking_it_keeps_them_all_else_the_most_the_room_holds() {
    let g: u64 = 1 << 30;
    let tp2 = layout(340 * MIB, 13_056, 512, 180 * MIB);
    let b = Budget {
        room: 16 * g + g / 2,
        engine: 0,
        lanes: 4,
        fixed: true,
        cache: 16 * g,
        snaps: Some(16),
        window: 1_048_576 + 8,
        engine_paged: true,
        slots_only: true,
        ..Budget::default()
    };
    assert_eq!(15, kv::plan(&tp2, &b).unwrap().snaps);
    let h = kv::holding(&tp2, &b, 16);
    assert_eq!(None, h.0);
    assert_eq!(15, h.1);
    let roomy = Budget { room: 24 * g, ..b };
    assert_eq!(Some(3), kv::holding(&tp2, &roomy, 16).0);
    let strip = Budget { room: 16 * g + 11 * g / 16, ..b };
    let three = Budget { asked: true, cache: 3 * g, ..strip };
    assert!(!kv::holds(&tp2, &three));
    assert_eq!(16, kv::plan(&tp2, &three).unwrap().snaps);
    assert_eq!(Some(3), kv::holding(&tp2, &strip, 16).0);
    let tp3 = layout(291 * MIB, 13_056, 512, 115 * MIB);
    let edge = Budget {
        room: 40 * g + 5 * g / 16,
        engine: 0,
        lanes: 8,
        fixed: true,
        cache: 16 * g,
        snaps: Some(32),
        window: 1_048_576 + 8,
        engine_paged: true,
        slots_only: true,
        ..Budget::default()
    };
    let e = kv::holding(&tp3, &edge, 32);
    assert_eq!(Some(4), e.0);
    assert_eq!(32, e.1);
}

fn now3() -> Layout {
    layout(327 * MIB, 13_056, 512, 168 * MIB)
}

fn share8() -> Budget {
    Budget {
        room: 0,
        engine: 0,
        lanes: 8,
        fixed: true,
        cache: 16 << 30,
        snaps: Some(32),
        window: 1_048_576 + 8,
        engine_paged: true,
        slots_only: true,
        ..Budget::default()
    }
}

/// Upstream: `kv_pool_band_test.zig:125  test "a named TF_KV_SHARE's slots come
/// where an asked cache goes, before the windows past the engine's own (#2987)"`.
#[test]
fn a_named_tf_kv_shares_slots_come_where_an_asked_cache_goes_before_the_windows_past_the_engines_own() {
    let g: u64 = 1 << 30;
    let n3 = now3();
    pinned(
        &n3,
        &share8(),
        &[Pin { room: 41 * g + 992 * MIB, plan: plan(8, 32, 0, 5538, 9632481280, 1910243328) }],
    );
    let asked = Budget { room: 41 * g + 992 * MIB, asked: true, cache: 6 * g, ..share8() };
    assert_eq!(5538, kv::plan(&n3, &asked).unwrap().pages);
    let tp2 = layout(340 * MIB, 13_056, 512, 180 * MIB);
    let share4 = Budget {
        room: 0,
        engine: 0,
        lanes: 4,
        fixed: true,
        cache: 16 * g,
        snaps: Some(16),
        window: 630_000 + 8,
        engine_paged: true,
        slots_only: true,
        ..Budget::default()
    };
    pinned(
        &tp2,
        &share4,
        &[
            Pin { room: 16 * g + 2 * g / 5, plan: plan(4, 16, 0, 2022, 5271034265, 0) },
            Pin { room: 17 * g + g / 20, plan: plan(4, 16, 0, 2126, 5968966451, 0) },
            Pin { room: 17 * g + g / 10, plan: plan(4, 16, 0, 2134, 6022653542, 0) },
            Pin { room: 17 * g + g / 5, plan: plan(4, 16, 0, 2151, 6130027724, 0) },
        ],
    );
    let tp3 = layout(291 * MIB, 13_056, 512, 115 * MIB);
    pinned(
        &tp3,
        &share8(),
        &[
            Pin { room: 40 * g + 5 * g / 16, plan: plan(8, 32, 0, 5578, 9896722432, 3424387072) },
            Pin { room: 40 * g + 3 * g / 8, plan: plan(8, 32, 0, 5588, 9963831296, 3357278208) },
            Pin { room: 41 * g + g / 8, plan: plan(8, 32, 0, 5709, 10769137664, 2551971840) },
        ],
    );
}

/// Upstream: `kv_pool_band_test.zig:152  test "plans stand where today's keeps
/// all n, without TF_KV_SHARE, beside --prompt-cache-gib and at kept_ppm"`.
#[test]
fn plans_stand_where_todays_keeps_all_n_without_tf_kv_share_beside_prompt_cache_gib_and_at_kept_ppm() {
    let g: u64 = 1 << 30;
    let n3 = now3();
    pinned(
        &n3,
        &share8(),
        &[Pin { room: 37 * g + 252 * MIB, plan: plan(8, 32, 0, 4780, 4561567744, 6981156864) }],
    );
    let asked = Budget { asked: true, cache: 6 * g, ..share8() };
    pinned(
        &n3,
        &asked,
        &[Pin { room: 41 * g + 992 * MIB, plan: plan(8, 32, 0, 5538, 805306368, 0) }],
    );
    let mut copies = n3;
    copies.snap_bytes = 0;
    pinned(
        &copies,
        &Budget { room: 0, engine: 0, lanes: 8, fixed: true, cache: 16 * g, window: 1_048_576 + 8, engine_paged: true, ..Budget::default() },
        &[
            Pin { room: 37 * g + 252 * MIB, plan: plan(8, 0, 10198712320, 4098, 0, 6981156864) },
            Pin { room: 41 * g + 992 * MIB, plan: plan(8, 0, 1572732928, 6147, 0, 15607136256) },
        ],
    );
    let gemma = layout(7_864_384, 2_048, 256, 0);
    pinned(
        &gemma,
        &Budget { room: 0, engine: 0, lanes: 8, cache: 16 * MIB, window: 4096, engine_paged: true, kept_ppm: 1_000_000, ..Budget::default() },
        &[
            Pin { room: 24 * MIB, plan: plan(2, 0, 0, 32, 524224, 7864320) },
            Pin { room: 64 * MIB, plan: plan(7, 0, 0, 37, 3145344, 5242880) },
            Pin { room: 112 * MIB, plan: plan(8, 0, 0, 118, 3669568, 13107648) },
            Pin { room: 160 * MIB, plan: plan(8, 0, 0, 160, 16777216, 0) },
        ],
    );
}

/// Upstream: `kv_pool_band_test.zig:176  test "with --parallel named,
/// TF_KV_SHARE's kept states never fall as the room grows: no band, no window's edge"`.
#[test]
fn with_parallel_named_tf_kv_shares_kept_states_never_fall_as_the_room_grows_no_band_no_windows_edge() {
    let g: u64 = 1 << 30;
    let tp2 = layout(340 * MIB, 13_056, 512, 180 * MIB);
    let n3 = now3();
    let cases = [
        (layout(291 * MIB, 13_056, 512, 115 * MIB), 8u32, 32usize, 1_048_576u64 + 8),
        (n3, 8, 32, 1_048_576 + 8),
        (tp2, 4, 16, 630_000 + 8),
        (tp2, 4, 16, 1_048_576 + 8),
    ];
    for (l, lanes, snaps, window) in cases {
        let mut last: usize = 0;
        let mut room: u64 = 8 * g;
        while room <= 64 * g {
            if let Ok(p) = kv::plan(
                &l,
                &Budget {
                    room,
                    engine: 0,
                    lanes,
                    fixed: true,
                    cache: 16 * g,
                    snaps: Some(snaps),
                    window,
                    engine_paged: true,
                    slots_only: true,
                    ..Budget::default()
                },
            ) {
                assert!(p.snaps >= last);
                last = p.snaps;
            }
            room += 64 * MIB;
        }
        assert_eq!(snaps, last);
    }
}
