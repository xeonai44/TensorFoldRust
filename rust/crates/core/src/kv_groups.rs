//! A pool's groups sized by bytes: a kind's bytes a row, the rows one page's
//! bytes hold of it, and what it pads.
//!
//! Port of `zig/src/core/kv_groups.zig` (112 lines).

/// What a group caches: every row, a sliding window's rows, a stream's fixed
/// state, a drafter's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Full,
    Window,
    State,
    Draft,
}

/// One kind's bytes: a row in one layer and the layers holding it (a state: a
/// stream's bytes, one layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub kind: Kind,
    pub row: u64,
    pub layers: u32,
}

impl Group {
    /// Bytes one row adds over every layer of the group (a state: a stream's
    /// bytes).
    pub fn bytes(&self) -> u64 {
        self.row * u64::from(self.layers)
    }

    /// A group of `layers` layers whose rows add `total` bytes over all of
    /// them; none when they don't split evenly.
    pub fn split(kind: Kind, total: u64, layers: u32) -> Option<Group> {
        if layers == 0 || total % u64::from(layers) != 0 {
            return None;
        }
        Some(Group {
            kind,
            row: total / u64::from(layers),
            layers,
        })
    }
}

/// A group on pages: whole rows a page holds (0 for a state), the pages it
/// takes, and the bytes they leave unused.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fit {
    pub rows: u64,
    pub pages: u64,
    pub pad: u64,
}

/// Rows of `row` bytes in a page of `page` bytes, and the tail past them.
pub fn rows(row: u64, page: u64) -> Fit {
    let n = page / row;
    Fit {
        rows: n,
        pages: 1,
        pad: page - n * row,
    }
}

/// Whole pages of `page` bytes that hold `bytes`, and the tail of the last
/// one.
pub fn state(bytes: u64, page: u64) -> Fit {
    let n = bytes.div_ceil(page);
    Fit {
        rows: 0,
        pages: n,
        pad: n * page - bytes,
    }
}

/// What the load report reads: the pool's group and page, and the kinds
/// beside it in or outside the pool.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub full: Group,
    /// The family names the full group's layers; false: its row is a token's
    /// bytes over all of them.
    pub named: bool,
    pub page_rows: u32,
    /// Rows outside the pool: a sliding window's rings.
    pub window: Option<Group>,
    /// A stream's state as a run of the pool's pages.
    pub run: u64,
    /// A kept snapshot's slot outside the pool.
    pub snap: u64,
}

impl Shape {
    /// One layer's share of a page: the rows of the full group's layer a page
    /// holds.
    pub fn layer_page(&self) -> u64 {
        self.full.row * u64::from(self.page_rows)
    }

    pub fn page_bytes(&self) -> u64 {
        self.full.bytes() * u64::from(self.page_rows)
    }
}

fn ratio(x: u64, y: u64) -> f64 {
    x as f64 / y as f64
}

fn pct(pad: u64, of: u64) -> f64 {
    if of == 0 { 0.0 } else { 100.0 * ratio(pad, of) }
}

/// Bytes as B, KiB or MiB.
fn size(bytes: u64) -> String {
    if bytes < 1 << 10 {
        format!("{bytes} B")
    } else if bytes < 1 << 20 {
        format!("{:.2} KiB", ratio(bytes, 1 << 10))
    } else {
        format!("{:.2} MiB", ratio(bytes, 1 << 20))
    }
}

/// The load report: a line of each group's bytes a row, rows a page and
/// padding, apart from the startup line.
pub fn line(s: &Shape) -> String {
    let mut o = String::new();
    let page = s.page_bytes();
    o.push_str(&format!(
        "KV page groups: one page {}, {} rows of the full group; full: ",
        size(page),
        s.page_rows
    ));
    rows_part(&mut o, s.full, s);
    if let Some(g) = s.window {
        o.push_str("; window, outside the pool: ");
        rows_part(&mut o, g, s);
    }
    if s.run > 0 {
        state_part(&mut o, "state run, in the pool", s.run, page);
    }
    if s.snap > 0 {
        state_part(&mut o, "snapshot, outside the pool", s.snap, page);
    }
    o
}

fn rows_part(o: &mut String, g: Group, s: &Shape) {
    let f = rows(g.row, s.layer_page());
    if g.kind == Kind::Full && !s.named {
        o.push_str(&format!(
            "layers not named, {} a token, {} rows a page, {} padding ({:.1} %)",
            size(g.row),
            f.rows,
            size(f.pad),
            pct(f.pad, s.layer_page())
        ));
        return;
    }
    o.push_str(&format!(
        "{} layer{} x {} a row",
        g.layers,
        if g.layers == 1 { "" } else { "s" },
        size(g.row)
    ));
    if g.kind != Kind::Full {
        o.push_str(&format!(" ({:.2}x a full row)", ratio(g.row, s.full.row)));
    }
    o.push_str(&format!(
        ", {} rows a layer's page, {} padding ({:.1} %)",
        f.rows,
        size(f.pad),
        pct(f.pad, s.layer_page())
    ));
}

fn state_part(o: &mut String, what: &str, bytes: u64, page: u64) {
    let f = state(bytes, page);
    o.push_str(&format!(
        "; {what}: {} on {} page{}, {} padding ({:.1} %)",
        size(bytes),
        f.pages,
        if f.pages == 1 { "" } else { "s" },
        size(f.pad),
        pct(f.pad, f.pages * page)
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_group_splits_evenly_or_not() {
        let g = Group::split(Kind::Full, 1024, 4).unwrap();
        assert_eq!(
            g,
            Group {
                kind: Kind::Full,
                row: 256,
                layers: 4
            }
        );
        assert_eq!(g.bytes(), 1024);
        assert_eq!(Group::split(Kind::Window, 1024, 3), None);
        assert_eq!(Group::split(Kind::State, 1024, 0), None);
    }

    #[test]
    fn the_rows_and_pages_count_their_padding() {
        assert_eq!(
            rows(128, 1024),
            Fit {
                rows: 8,
                pages: 1,
                pad: 0
            }
        );
        assert_eq!(
            rows(100, 1024),
            Fit {
                rows: 10,
                pages: 1,
                pad: 24
            }
        );
        assert_eq!(
            state(1500, 1024),
            Fit {
                rows: 0,
                pages: 2,
                pad: 548
            }
        );
        assert_eq!(
            state(2048, 1024),
            Fit {
                rows: 0,
                pages: 2,
                pad: 0
            }
        );
    }

    /// The report line names each group and its padding (kv_groups.zig:37).
    #[test]
    fn the_line_names_every_group() {
        let s = Shape {
            full: Group {
                kind: Kind::Full,
                row: 128,
                layers: 4,
            },
            named: true,
            page_rows: 8,
            window: Some(Group {
                kind: Kind::Window,
                row: 256,
                layers: 1,
            }),
            run: 1500,
            snap: 2048,
        };
        assert_eq!(s.layer_page(), 1024);
        assert_eq!(s.page_bytes(), 4096);
        let text = line(&s);
        assert!(text.starts_with("KV page groups: one page 4.00 KiB, 8 rows of the full group; full: 4 layers x 128 B a row, 8 rows a layer's page, 0 B padding (0.0 %)"));
        assert!(text.contains("; window, outside the pool: 1 layer x 256 B a row (2.00x a full row), 4 rows a layer's page, 0 B padding (0.0 %)"));
        assert!(
            text.contains(
                "; state run, in the pool: 1.46 KiB on 1 page, 2.54 KiB padding (63.4 %)"
            )
        );
        assert!(
            text.contains("; snapshot, outside the pool: 2.00 KiB on 1 page, 2.00 KiB padding (50.0 %)")
        );
        // an unnamed full group reports its token bytes instead
        let unnamed = Shape { named: false, ..s };
        assert!(
            line(&unnamed)
                .contains("layers not named, 128 B a token, 8 rows a page, 0 B padding (0.0 %)")
        );
    }
}
