//! QK row dispatches for plain Qwen27 matrices.
//!
//! Port of `zig/src/families/qwen27/quant_qk.zig` (16 lines): the bounded
//! 128-row dispatch loop over prepared or self-encoded group sums, computing
//! each row block's x/y/sums offsets and barrier only for the own-sums path.
//! Upstream's `anytype` pipeline/encoder/matrix arguments become the
//! [`QkEncode`], [`RefView`] and [`OwnSums`] traits so the loop is host
//! testable without a Metal device; the live dispatch rides the macos-only
//! `quant_gpu` path.
//!
//! Upstream: `quant_qk.zig:4  pub fn encode`.

/// The reg kernel's row capacity (upstream `lane_projection.reg_rows`, 128).
pub const REG_ROWS: u32 = 128;

/// Why the plain-QK loop refused (the pipeline's or the own-sums encoder's
/// refusal).
#[derive(Debug)]
pub enum Error<QE, OE> {
    Qk(QE),
    Own(OE),
}

impl<QE: std::fmt::Display, OE: std::fmt::Display> std::fmt::Display for Error<QE, OE> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Qk(e) => write!(f, "{e}"),
            Error::Own(e) => write!(f, "{e}"),
        }
    }
}

impl<QE: std::error::Error + 'static, OE: std::error::Error + 'static> std::error::Error
    for Error<QE, OE>
{
}

/// A borrowed buffer view whose offset can be advanced by a byte delta
/// (upstream `lane.Ref`).
pub trait RefView: Clone {
    fn moved(&self, delta: usize) -> Self;
}

/// The command encoder's barrier (upstream `e.barrier`).
pub trait Encoder {
    fn barrier(&mut self);
}

/// The plain matrix's dispatch state (`p` upstream): its columns/rows and
/// its packed words and metadata refs.
#[derive(Clone)]
pub struct Layout<R> {
    pub n: u32,
    pub k: u32,
    pub words: R,
    pub pairs: R,
}

/// Group sums (`lane.Sums`): the sums ref and row stride.
#[derive(Clone)]
pub struct Sums<R> {
    pub ref_: R,
    pub stride: u32,
}

impl<R> Sums<R> {
    pub fn new(ref_: R, stride: u32) -> Sums<R> {
        Sums { ref_, stride }
    }
}

/// The qk pipeline cache's encode (upstream `qks.encode`).
pub trait QkEncode<R: RefView> {
    type Error;

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        e: &mut dyn Encoder,
        n: u32,
        k: u32,
        sk: u32,
        x: R,
        w: R,
        sb: R,
        sums: Sums<R>,
        y: R,
        rows: u32,
    ) -> Result<(), Self::Error>;
}

/// The reg entry's own sums encoder (`own.value_ptr.encodeOwnSums`).
pub trait OwnSums<R: RefView> {
    type Error;

    fn encode_own_sums(
        &mut self,
        e: &mut dyn Encoder,
        x: R,
        rows: u32,
    ) -> Result<Sums<R>, Self::Error>;
}

/// The bounded plain-QK loop: `rows` at most 128 a dispatch, the producer's
/// prepared sums when `xs` is present, else the reg entry's own sums plus a
/// trailing barrier (upstream `quant_qk.zig:4  encode`).
#[allow(clippy::too_many_arguments)]
pub fn encode<R, Q, O>(
    qks: &mut Q,
    e: &mut dyn Encoder,
    p: &Layout<R>,
    x: &R,
    xs: Option<&Sums<R>>,
    y: &R,
    rows: u32,
    sk: u32,
    mut own: Option<&mut O>,
) -> Result<(), Error<Q::Error, O::Error>>
where
    R: RefView,
    Q: QkEncode<R>,
    O: OwnSums<R>,
{
    let w = p.words.clone();
    let sb = p.pairs.clone();
    let mut first: u32 = 0;
    while first < rows {
        let take = (rows - first).min(REG_ROWS);
        let xr = x.moved(first as usize * p.k as usize * 2);
        let yr = y.moved(first as usize * p.n as usize * 2);
        let sums = match xs {
            Some(s) => Sums {
                ref_: s.ref_.moved(first as usize * 4),
                stride: s.stride,
            },
            None => own
                .as_deref_mut()
                .expect("own sums encoder when no prepared sums")
                .encode_own_sums(e, xr.clone(), take)
                .map_err(Error::Own)?,
        };
        qks.encode(
            e,
            p.n,
            p.k,
            sk,
            xr,
            w.clone(),
            sb.clone(),
            sums,
            yr,
            take,
        )
        .map_err(Error::Qk)?;
        if xs.is_none() {
            e.barrier();
        }
        first += REG_ROWS;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum FakeError {
        Failed,
    }

    impl std::fmt::Display for FakeError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Failed")
        }
    }

    impl std::error::Error for FakeError {}

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct FakeRef {
        buffer: &'static str,
        offset: usize,
    }

    impl RefView for FakeRef {
        fn moved(&self, delta: usize) -> Self {
            FakeRef {
                buffer: self.buffer,
                offset: self.offset + delta,
            }
        }
    }

    #[derive(Default)]
    struct Events {
        log: Vec<String>,
        barriers: u32,
        calls: Vec<Call>,
        own_calls: Vec<(FakeRef, u32)>,
    }

    struct Call {
        n: u32,
        k: u32,
        sk: u32,
        x: FakeRef,
        w: FakeRef,
        sb: FakeRef,
        sums: (FakeRef, u32),
        y: FakeRef,
        rows: u32,
    }

    struct FakeEncoder {
        events: Rc<RefCell<Events>>,
    }

    impl Encoder for FakeEncoder {
        fn barrier(&mut self) {
            let mut events = self.events.borrow_mut();
            events.barriers += 1;
            events.log.push("barrier".to_string());
        }
    }

    struct FakeQks {
        events: Rc<RefCell<Events>>,
    }

    impl QkEncode<FakeRef> for FakeQks {
        type Error = FakeError;

        fn encode(
            &mut self,
            _e: &mut dyn Encoder,
            n: u32,
            k: u32,
            sk: u32,
            x: FakeRef,
            w: FakeRef,
            sb: FakeRef,
            sums: Sums<FakeRef>,
            y: FakeRef,
            rows: u32,
        ) -> Result<(), FakeError> {
            let mut events = self.events.borrow_mut();
            events.log.push(format!("qk:{rows}"));
            events.calls.push(Call {
                n,
                k,
                sk,
                x,
                w,
                sb,
                sums: (sums.ref_, sums.stride),
                y,
                rows,
            });
            Ok(())
        }
    }

    struct FakeOwn {
        events: Rc<RefCell<Events>>,
    }

    impl OwnSums<FakeRef> for FakeOwn {
        type Error = FakeError;

        fn encode_own_sums(
            &mut self,
            _e: &mut dyn Encoder,
            x: FakeRef,
            rows: u32,
        ) -> Result<Sums<FakeRef>, FakeError> {
            let mut events = self.events.borrow_mut();
            events.log.push(format!("own:{rows}"));
            events.own_calls.push((x.clone(), rows));
            Ok(Sums {
                ref_: FakeRef {
                    buffer: "sums",
                    offset: 0,
                },
                stride: 16 * rows.div_ceil(16),
            })
        }
    }

    fn layout() -> Layout<FakeRef> {
        Layout {
            n: 2048,
            k: 5120,
            words: FakeRef {
                buffer: "words",
                offset: 64,
            },
            pairs: FakeRef {
                buffer: "pairs",
                offset: 128,
            },
        }
    }

    /// Port-added walk: 300 rows split 128/128/44 with prepared sums, sums
    /// refs shifted by four bytes a row and no own-sums or barrier calls.
    #[test]
    fn prepared_sums_loop_dispatches_128_row_blocks_shifted_offset_and_no_barrier() {
        let events = Rc::new(RefCell::new(Events::default()));
        let mut qks = FakeQks {
            events: Rc::clone(&events),
        };
        let mut enc = FakeEncoder {
            events: Rc::clone(&events),
        };
        let p = layout();
        let x = FakeRef {
            buffer: "x",
            offset: 32,
        };
        let y = FakeRef {
            buffer: "y",
            offset: 96,
        };
        let xs = Sums::new(
            FakeRef {
                buffer: "xs",
                offset: 12,
            },
            320,
        );
        let no_own: Option<&mut FakeOwn> = None;
        encode::<FakeRef, _, FakeOwn>(
            &mut qks,
            &mut enc,
            &p,
            &x,
            Some(&xs),
            &y,
            300,
            2,
            no_own,
        )
        .unwrap();
        let e = events.borrow();
        assert_eq!(3, e.calls.len());
        assert_eq!(0, e.barriers);
        assert!(e.own_calls.is_empty());
        assert_eq!(vec!["qk:128", "qk:128", "qk:44"], e.log);
        let expect_rows = [128u32, 128, 44];
        let firsts = [0u32, 128, 256];
        for (i, call) in e.calls.iter().enumerate() {
            let first = firsts[i];
            assert_eq!(expect_rows[i], call.rows);
            assert_eq!(2048, call.n);
            assert_eq!(5120, call.k);
            assert_eq!(2, call.sk);
            assert_eq!(32 + first as usize * 5120 * 2, call.x.offset);
            assert_eq!(96 + first as usize * 2048 * 2, call.y.offset);
            assert_eq!(("words", 64), (call.w.buffer, call.w.offset));
            assert_eq!(("pairs", 128), (call.sb.buffer, call.sb.offset));
            assert_eq!("xs", call.sums.0.buffer);
            assert_eq!(12 + first as usize * 4, call.sums.0.offset);
            assert_eq!(320, call.sums.1);
        }
    }

    /// Port-added walk: without prepared sums the reg entry writes each
    /// block's own sums and the loop barriers after every dispatch.
    #[test]
    fn own_sums_loop_uses_take_rows_and_barriers_after_each_dispatch() {
        let events = Rc::new(RefCell::new(Events::default()));
        let mut qks = FakeQks {
            events: Rc::clone(&events),
        };
        let mut enc = FakeEncoder {
            events: Rc::clone(&events),
        };
        let mut own = FakeOwn {
            events: Rc::clone(&events),
        };
        let p = layout();
        let x = FakeRef {
            buffer: "x",
            offset: 0,
        };
        let y = FakeRef {
            buffer: "y",
            offset: 16,
        };
        encode::<FakeRef, _, _>(
            &mut qks,
            &mut enc,
            &p,
            &x,
            None,
            &y,
            260,
            4,
            Some(&mut own),
        )
        .unwrap();
        let e = events.borrow();
        assert_eq!(3, e.calls.len());
        assert_eq!(3, e.barriers);
        assert_eq!(
            vec![
                "own:128",
                "qk:128",
                "barrier",
                "own:128",
                "qk:128",
                "barrier",
                "own:4",
                "qk:4",
                "barrier"
            ],
            e.log
        );
        assert_eq!(
            vec![
                (
                    FakeRef {
                        buffer: "x",
                        offset: 0
                    },
                    128
                ),
                (
                    FakeRef {
                        buffer: "x",
                        offset: 128 * 5120 * 2
                    },
                    128
                ),
                (
                    FakeRef {
                        buffer: "x",
                        offset: 256 * 5120 * 2
                    },
                    4
                ),
            ],
            e.own_calls
        );
        assert_eq!(128, e.calls[0].sums.1);
        assert_eq!(16, e.calls[2].sums.1);
    }

    /// Port-added: zero rows dispatch nothing, and a qk refusal propagates.
    #[test]
    fn zero_rows_dispatches_nothing_and_qk_refusals_propagate() {
        let events = Rc::new(RefCell::new(Events::default()));
        let mut qks = FakeQks {
            events: Rc::clone(&events),
        };
        let mut enc = FakeEncoder {
            events: Rc::clone(&events),
        };
        let p = layout();
        let x = FakeRef {
            buffer: "x",
            offset: 0,
        };
        let y = FakeRef {
            buffer: "y",
            offset: 0,
        };
        let no_own: Option<&mut FakeOwn> = None;
        encode::<FakeRef, _, FakeOwn>(
            &mut qks,
            &mut enc,
            &p,
            &x,
            None,
            &y,
            0,
            1,
            no_own,
        )
        .unwrap();
        assert!(events.borrow().log.is_empty());

        struct Refusing;
        impl QkEncode<FakeRef> for Refusing {
            type Error = FakeError;
            fn encode(
                &mut self,
                _e: &mut dyn Encoder,
                _n: u32,
                _k: u32,
                _sk: u32,
                _x: FakeRef,
                _w: FakeRef,
                _sb: FakeRef,
                _sums: Sums<FakeRef>,
                _y: FakeRef,
                _rows: u32,
            ) -> Result<(), FakeError> {
                Err(FakeError::Failed)
            }
        }
        let mut refusing = Refusing;
        let xs = Sums::new(
            FakeRef {
                buffer: "xs",
                offset: 0,
            },
            16,
        );
        let no_own: Option<&mut FakeOwn> = None;
        let err = encode::<FakeRef, _, FakeOwn>(
            &mut refusing,
            &mut enc,
            &p,
            &x,
            Some(&xs),
            &y,
            1,
            1,
            no_own,
        )
        .unwrap_err();
        assert!(matches!(err, Error::Qk(FakeError::Failed)));
    }
}
