//! DeepSeek-V4.1's startup settings, reported by each rank after its model
//! loads.
//!
//! Port of `families/deepseek_v41/serve_line.zig` (116 lines).

/// Whether a setting was left to the engine's default or set by the
/// environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Default,
    Set,
}

/// The accepted transport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Comm {
    Nccl,
    Mailbox,
    Roce,
}

/// A resolved setting: the engine's on/off state and where it came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value {
    pub on: bool,
    pub source: Source,
}

/// The transport and its provenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommSetting {
    pub kind: Comm,
    pub source: Source,
}

/// The settings a repeated-prompt A/B compares, as the engine resolved them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub pieces_floor: Value,
    pub comm: CommSetting,
    pub graphs: Value,
    pub side_streams: Value,
    pub ignored_roce: bool,
}

/// State comes from the loaded engine; only its provenance comes from the
/// environment (the getter answers a variable's presence, upstream's `Get`).
pub fn resolved(
    pieces_floor: bool,
    comm: Comm,
    graphs: bool,
    side_streams: bool,
    get: &dyn Fn(&str) -> Option<String>,
) -> Settings {
    Settings {
        pieces_floor: Value {
            on: pieces_floor,
            source: source(get("TF_DSV41_PIECES_FLOOR")),
        },
        comm: CommSetting {
            kind: comm,
            source: source(get("TF_COMM_BACKEND")),
        },
        graphs: Value {
            on: graphs,
            source: source(get("TF_DSV41_ROUND_GRAPH")),
        },
        side_streams: Value {
            on: side_streams,
            source: source(get("TF_DSV41_BRANCHES")),
        },
        ignored_roce: get("TF_ROCE").is_some(),
    }
}

fn source(set: Option<String>) -> Source {
    if set.is_some() {
        Source::Set
    } else {
        Source::Default
    }
}

fn value(v: Value) -> &'static str {
    match (v.on, v.source) {
        (true, Source::Set) => "1(set)",
        (true, Source::Default) => "1(default)",
        (false, Source::Set) => "0(set)",
        (false, Source::Default) => "0(default)",
    }
}

fn comm_name(c: Comm) -> &'static str {
    match c {
        Comm::Nccl => "nccl",
        Comm::Mailbox => "mailbox",
        Comm::Roce => "roce",
    }
}

fn source_name(s: Source) -> &'static str {
    match s {
        Source::Default => "default",
        Source::Set => "set",
    }
}

/// Each rank prints its accepted transport and resolved state, with the
/// source of each setting.
pub fn line(s: Settings) -> String {
    format!(
        "dsv41 serve: pieces_floor={} comm={}({}) graphs={} side_streams={}",
        value(s.pieces_floor),
        comm_name(s.comm.kind),
        source_name(s.comm.source),
        value(s.graphs),
        value(s.side_streams)
    )
}

/// Called once at startup on each rank; the notice describes an ignored
/// variable, not a transport choice.
pub fn print(s: Settings, output: &mut dyn FnMut(&str)) {
    output(&line(s));
    if s.ignored_roce {
        output("dsv41: TF_ROCE is ignored; DeepSeek uses TF_COMM_BACKEND for its transport");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn getter<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_owned())
        }
    }

    /// Upstream's first walk: the resolved state, its source mapping and identical rank settings
    /// (serve_line.zig:62).
    #[test]
    fn the_line_maps_each_setting_to_its_source() {
        let unset = line(resolved(false, Comm::Nccl, false, false, &getter(&[])));
        assert_eq!(
            unset,
            "dsv41 serve: pieces_floor=0(default) comm=nccl(default) graphs=0(default) side_streams=0(default)"
        );
        let off_pairs = [
            ("TF_DSV41_PIECES_FLOOR", "0"),
            ("TF_COMM_BACKEND", "nccl"),
            ("TF_DSV41_ROUND_GRAPH", "0"),
            ("TF_DSV41_BRANCHES", "0"),
        ];
        let off = line(resolved(
            false,
            Comm::Nccl,
            false,
            false,
            &getter(&off_pairs),
        ));
        assert_eq!(
            off,
            "dsv41 serve: pieces_floor=0(set) comm=nccl(set) graphs=0(set) side_streams=0(set)"
        );
        let on_pairs = [
            ("TF_DSV41_PIECES_FLOOR", "1"),
            ("TF_DSV41_ROUND_GRAPH", "1"),
        ];
        let on = resolved(true, Comm::Roce, true, true, &getter(&on_pairs));
        assert_eq!(
            line(on),
            "dsv41 serve: pieces_floor=1(set) comm=roce(default) graphs=1(set) side_streams=1(default)"
        );
        assert_eq!(
            line(on),
            line(resolved(true, Comm::Roce, true, true, &getter(&on_pairs)))
        );
        // the accepted transport can differ from the requested backend after a session fallback
        let asked = [("TF_COMM_BACKEND", "roce")];
        assert_eq!(
            line(resolved(false, Comm::Nccl, false, false, &getter(&asked))),
            "dsv41 serve: pieces_floor=0(default) comm=nccl(set) graphs=0(default) side_streams=0(default)"
        );
        assert_eq!(
            resolved(false, Comm::Mailbox, false, false, &getter(&asked))
                .comm
                .kind,
            Comm::Mailbox
        );
    }

    /// Upstream's second walk: TF_ROCE alone never marks the accepted transport as set
    /// (serve_line.zig:82).
    #[test]
    fn tf_roce_alone_never_marks_the_transport() {
        for raw in ["0", "1", ""] {
            let pairs = [("TF_ROCE", raw)];
            let s = resolved(false, Comm::Roce, false, false, &getter(&pairs));
            assert_eq!(s.comm.source, Source::Default);
            assert!(s.ignored_roce);
            assert!(line(s).contains("comm=roce(default)"));
        }
        let pairs = [("TF_ROCE", "0"), ("TF_COMM_BACKEND", "nccl")];
        assert_eq!(
            resolved(false, Comm::Nccl, false, false, &getter(&pairs))
                .comm
                .source,
            Source::Set
        );
    }

    /// Upstream's third walk: one ignored-variable notice per startup, none when absent
    /// (serve_line.zig:96).
    #[test]
    fn the_notice_is_printed_once() {
        let settings = std::cell::Cell::new(0);
        let notices = std::cell::Cell::new(0);
        let mut capture = |text: &str| {
            if text.starts_with("dsv41 serve:") {
                settings.set(settings.get() + 1);
            }
            if text.contains("TF_ROCE is ignored") {
                notices.set(notices.get() + 1);
            }
        };
        print(
            resolved(false, Comm::Nccl, false, false, &getter(&[])),
            &mut capture,
        );
        assert_eq!(settings.get(), 1);
        assert_eq!(notices.get(), 0);
        print(
            resolved(
                false,
                Comm::Roce,
                false,
                false,
                &getter(&[("TF_ROCE", "0")]),
            ),
            &mut capture,
        );
        assert_eq!(settings.get(), 2);
        assert_eq!(notices.get(), 1);
    }
}
