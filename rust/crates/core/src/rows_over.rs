//! Why a save found no room under --learn-gib: the sums weighed, and what
//! the sweep of other identities could not do.
//!
//! Port of `zig/src/core/rows_over.zig` (68 lines). The Zig module's
//! `anyerror` values become the port's error names (their Display text).

/// The weighed sums and the sweep's first failures (upstream rows_over.zig:4
/// Over).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Over {
    pub others: u64,
    pub held: u64,
    pub bytes: u64,
    pub cap: u64,
    /// the other identity being sized when sizing failed (None: the root could
    /// not be listed)
    pub bad: Option<u64>,
    /// the other identities could not be listed or sized, so none was swept
    pub unsized_: Option<Refused>, // upstream's `unsized`, a Rust keyword
    /// the first other identity the sweep could not size or remove
    pub refused: Option<Refused>,
    /// past the sweep, this identity had no state of its own left to evict
    pub empty: bool,
}

/// One failure: the identity (when known) and the error's name
/// (upstream's `Refused`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    pub id: Option<u64>,
    pub err: String,
}

impl Over {
    /// The sums room() weighs; what the sweep meets is added as it goes.
    pub fn weigh(others: u64, held: u64, bytes: u64, cap: u64) -> Over {
        Over {
            others,
            held,
            bytes,
            cap,
            ..Over::default()
        }
    }

    /// The other identities' bytes, or None with the failure (and the
    /// identity in `bad` it names) kept.
    pub fn total<E: std::fmt::Display>(&mut self, sized: Result<u64, E>) -> Option<u64> {
        match sized {
            Ok(n) => Some(n),
            Err(err) => {
                self.unsized_ = Some(Refused {
                    id: self.bad,
                    err: err.to_string(),
                });
                None
            }
        }
    }

    /// A step of the sweep on identity `id`: its value, or None with the
    /// first failure kept.
    pub fn step<T, E: std::fmt::Display>(&mut self, result: Result<T, E>, id: u64) -> Option<T> {
        match result {
            Ok(v) => Some(v),
            Err(err) => {
                if self.refused.is_none() {
                    self.refused = Some(Refused {
                        id: Some(id),
                        err: err.to_string(),
                    });
                }
                None
            }
        }
    }

    /// No state of this identity's own was left to evict: no room.
    pub fn none(&mut self) -> bool {
        self.empty = true;
        false
    }

    /// A skipped save's cause for the log: the error's name, and for
    /// OverCap this record.
    pub fn why<'a>(&'a self, err: &'a str) -> Why<'a> {
        Why { over: self, err }
    }

    /// The record's one-line form (upstream's `format`).
    pub fn format(&self) -> String {
        use std::fmt::Write;
        let mut w = String::new();
        if let Some(u) = &self.unsized_ {
            let _ = write!(w, "the other identities under the root could not be sized");
            if let Some(id) = u.id {
                let _ = write!(w, ": {id:016x}");
            }
            let _ = write!(w, " ({})", u.err);
            return w;
        }
        let _ = write!(
            w,
            "{} MiB in other identities, {} MiB of this one's and {} MiB new are over the {} MiB cap",
            self.others >> 20,
            self.held >> 20,
            self.bytes >> 20,
            self.cap >> 20
        );
        if let Some(r) = &self.refused {
            let _ = write!(
                w,
                "; other identity {:016x} was not removed ({})",
                r.id.unwrap_or(0),
                r.err
            );
        }
        if self.empty {
            let _ = write!(w, "; this identity has no state of its own left to evict");
        }
        w
    }
}

/// The caused record: the error's name, and for OverCap the over record.
pub struct Why<'a> {
    pub over: &'a Over,
    pub err: &'a str,
}

impl Why<'_> {
    pub fn format(&self) -> String {
        if self.err == "OverCap" {
            format!("OverCap: {}", self.over.format())
        } else {
            self.err.to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_record_names_the_sums_and_the_first_sweep_failure() {
        let mut o = Over::weigh(3 << 20, 1 << 20, 2 << 20, 4 << 20);
        assert_eq!(o.total(Ok::<u64, &str>(9)), Some(9));
        assert_eq!(o.unsized_, None);
        assert_eq!(o.step(Ok::<u8, &str>(7), 4), Some(7));
        assert_eq!(o.step(Err::<u8, &str>("boom"), 5), None);
        assert_eq!(o.step(Err::<u8, &str>("later"), 6), None);
        // the first failure is kept
        assert_eq!(o.refused.as_ref().unwrap().id, Some(5));
        let line = o.format();
        assert!(line.contains("3 MiB in other identities"));
        assert!(line.contains("over the 4 MiB cap"));
        assert!(line.contains("0000000000000005"));
        // the unsized case names the identity and the error
        let mut o = Over { bad: Some(0xab), ..Over::default() };
        assert_eq!(o.total(Err::<u64, &str>("io")), None);
        let line = o.format();
        assert!(line.contains("could not be sized: 00000000000000ab (io)"));
        // an empty identity says so
        let mut o = Over::default();
        assert!(!o.none());
        assert!(o.format().contains("no state of its own"));
        // the cause wrapper prints the record only for OverCap
        let o = Over::weigh(1, 1, 1, 0);
        assert!(o.why("OverCap").format().starts_with("OverCap: "));
        assert_eq!(o.why("Other").format(), "Other");
    }
}
