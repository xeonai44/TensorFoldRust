//! Calibrate the device contract's references and stress margins on the host;
//! this executes no GPU kernel.
//!
//! Port of `zig/src/core/exlr8_contract_cases_test.zig` (72 lines).

use std::sync::atomic::Ordering;

use tensorfold_core::contract::gates::{self, Fail, Verdict};
use tensorfold_core::contract::Gate;
use tensorfold_core::exlr8_codebooks::{Codebook, Trellis};
use tensorfold_core::exlr8_contract_cases::{
    Backend, Context, Data, DENSE_CASES,
};

#[derive(Default)]
struct Host {
    data: Option<Data>,
    out: Vec<f32>,
    out_bytes: Vec<u8>,
    inputs: Vec<u8>,
}

impl Host {
    fn reset(&mut self) {
        self.data = None;
        self.out.clear();
        self.out_bytes.clear();
        self.inputs.clear();
    }
}

impl Backend for Host {
    fn reset(&mut self) {
        Host::reset(self);
    }

    fn prepare(
        &mut self,
        data: &Data,
        rows: usize,
        _control: Option<Gate>,
    ) -> Result<(), Fail> {
        self.data = None;
        self.out = vec![f32::NAN; rows * 128];
        self.out_bytes = Vec::with_capacity(self.out.len() * 4);
        for v in &self.out {
            self.out_bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.inputs = Vec::with_capacity(data.x.len() * 4);
        for v in &data.x {
            self.inputs.extend_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }

    fn run(
        &mut self,
        data: &Data,
        rows: usize,
        _control: Option<Gate>,
        _calls: usize,
    ) -> Result<(), Fail> {
        data.reference(rows, &mut self.out)?;
        self.out_bytes.clear();
        self.out_bytes.reserve(self.out.len() * 4);
        for v in &self.out {
            self.out_bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }

    fn output_bytes(&mut self) -> Result<&[u8], Fail> {
        Ok(&self.out_bytes)
    }

    fn input_bytes(&mut self) -> Result<&[u8], Fail> {
        Ok(&self.inputs)
    }

    fn intact(&mut self) -> Result<bool, Fail> {
        Ok(true)
    }

    fn overlap(&mut self) -> bool {
        false
    }
}

/// Upstream: `exlr8_contract_cases_test.zig:47  test "EXLR8 contract
/// fixtures: FP32 reference meets FP64 bounds and reduced precision misses for
/// all books"`.
#[test]
fn exlr8_contract_fixtures_fp32_reference_meets_fp64_bounds_and_reduced_precision_misses_for_all_books()
{
    let was_quiet = gates::QUIET.swap(true, Ordering::Relaxed);
    for book in Codebook::ALL {
        let t = Trellis::init(if book.pair() { 3 } else { 8 }, book).unwrap();
        let mut ctx = Context::new(Host::default(), t, "host fixture calibration");
        ctx.max_rows = if book == Codebook::Mul1 || book == Codebook::Pmcgx {
            32
        } else {
            16
        };
        let mut k = ctx.kernel();
        assert_eq!(gates::nonfinite(&mut k, 11).unwrap(), Verdict::Pass);
        assert_eq!(gates::repeat(&mut k, 12).unwrap(), Verdict::Pass);
        assert_eq!(gates::shapes(&mut k, 13).unwrap(), Verdict::Pass);
        assert_eq!(gates::sums(&mut k, 14).unwrap(), Verdict::Pass);
    }
    gates::QUIET.store(was_quiet, Ordering::Relaxed);
}

/// Upstream: `exlr8_contract_cases_test.zig:61  test "EXLR8 dense contract
/// fixtures: every new layout calibrates bounds and accumulator stress on the
/// host"`.
#[test]
fn exlr8_dense_contract_fixtures_every_new_layout_calibrates_bounds_and_accumulator_stress_on_the_host()
{
    let was_quiet = gates::QUIET.swap(true, Ordering::Relaxed);
    let t = Trellis::init(3, Codebook::Pmul1xF16).unwrap();
    for kind in DENSE_CASES {
        let mut ctx = Context::new(Host::default(), t, "dense host fixture calibration");
        ctx.dense = Some(kind);
        ctx.max_rows = 32;
        let mut k = ctx.kernel();
        assert_eq!(gates::nonfinite(&mut k, 21).unwrap(), Verdict::Pass);
        assert_eq!(gates::repeat(&mut k, 22).unwrap(), Verdict::Pass);
        assert_eq!(gates::shapes(&mut k, 23).unwrap(), Verdict::Pass);
        assert_eq!(gates::sums(&mut k, 24).unwrap(), Verdict::Pass);
    }
    gates::QUIET.store(was_quiet, Ordering::Relaxed);
}
