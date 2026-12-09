//! Lane packs: words tiled, scale pairs group-major, and one run per bit
//! width when a fused stack mixes widths.
//!
//! Port of `zig/src/families/flashnext/pack_lane.zig`'s host half: the tensor
//! handles, the word permutation, the scale pairing, the run grouping, the
//! tiling rule, one run's pack and the stack writer over the widen module's
//! regroup view.

use crate::affine;
use crate::pack_io::Out;
use tensorfold_safetensors::Tensor;

/// Which of a quantized linear's three tensors (pack_lane.zig:9 Part).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Weight,
    Scales,
    Biases,
}

/// A checkpoint quantized linear's three tensors with its verified affine spec
/// (pack_lane.zig:12 Q).
#[derive(Clone, Debug)]
pub struct Q<'a> {
    pub w: Tensor<'a>,
    pub s: Tensor<'a>,
    pub b: Tensor<'a>,
    pub rows: usize,
    pub k: usize,
    pub kw: usize,
    pub spec: affine::Spec,
}

impl Q<'_> {
    /// One of the three tensors' bytes (pack_lane.zig:21 part).
    pub fn part(&self, which: Part) -> &[u8] {
        match which {
            Part::Weight => self.w.data,
            Part::Scales => self.s.data,
            Part::Biases => self.b.data,
        }
    }
}

/// The stored views a run packs: the checkpoint's tensor handles and the
/// widen module's byte view.
pub trait Member {
    fn part(&self, which: Part) -> &[u8];
    fn rows(&self) -> usize;
    fn kw(&self) -> usize;
    /// The scale table's columns (k / group).
    fn groups(&self) -> usize;
    fn spec(&self) -> affine::Spec;
}

impl Member for Q<'_> {
    fn part(&self, which: Part) -> &[u8] {
        Q::part(self, which)
    }
    fn rows(&self) -> usize {
        self.rows
    }
    fn kw(&self) -> usize {
        self.kw
    }
    fn groups(&self) -> usize {
        self.s.dim(1)
    }
    fn spec(&self) -> affine::Spec {
        self.spec
    }
}

impl Member for crate::pack::Q<'_> {
    fn part(&self, which: Part) -> &[u8] {
        match which {
            Part::Weight => self.w,
            Part::Scales => self.s,
            Part::Biases => self.b,
        }
    }
    fn rows(&self) -> usize {
        self.rows
    }
    fn kw(&self) -> usize {
        self.kw
    }
    fn groups(&self) -> usize {
        // the byte view carries no shape: its table is k / group
        self.k / self.spec.group
    }
    fn spec(&self) -> affine::Spec {
        self.spec
    }
}

/// The pack's refusals (the source's own set, this half of it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackError {
    LaneRowsNotFours,
}

impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PackError::LaneRowsNotFours => "LaneRowsNotFours",
        })
    }
}

impl std::error::Error for PackError {}

/// (K/GS, N, 2) bf16 (scale, bias) pairs, group-major, over a
/// row-concatenated stack (pack_lane.zig:50 packScales).
///
/// # Panics
/// With no members.
pub fn pack_scales<M: Member>(members: &[M]) -> Vec<u8> {
    assert!(!members.is_empty(), "a lane stack has members");
    let rows: usize = members.iter().map(Member::rows).sum();
    let kg = members[0].groups();
    let mut out = vec![0u8; kg * rows * 4];
    let mut at: usize = 0;
    for m in members {
        let s16: Vec<u16> = m
            .part(Part::Scales)
            .chunks_exact(2)
            .map(|c| u16::from_ne_bytes(c.try_into().expect("2 bytes")))
            .collect();
        let b16: Vec<u16> = m
            .part(Part::Biases)
            .chunks_exact(2)
            .map(|c| u16::from_ne_bytes(c.try_into().expect("2 bytes")))
            .collect();
        for g in 0..kg {
            for j in 0..m.rows() {
                let pair = (g * rows + at + j) * 4;
                out[pair..pair + 2].copy_from_slice(&s16[j * kg + g].to_ne_bytes());
                out[pair + 2..pair + 4].copy_from_slice(&b16[j * kg + g].to_ne_bytes());
            }
        }
        at += m.rows();
    }
    out
}

/// Row-concatenated members in the checkpoint's own MLX layout: a pure byte
/// move per member (pack_lane.zig:73 concatPart).
pub fn concat_part<M: Member>(members: &[M], part: Part) -> Vec<u8> {
    let n: usize = members.iter().map(|m| m.part(part).len()).sum();
    let mut out = Vec::with_capacity(n);
    for m in members {
        out.extend_from_slice(m.part(part));
    }
    out
}

/// One width's `.wq` (tiled, or MLX's layout when ragged) and `.sbt`
/// group-major pairs (pack_lane.zig:118 putRun).
///
/// # Errors
/// [`PackError::LaneRowsNotFours`] when the rows are not whole column pairs.
pub fn put_run<M: Member>(out: &mut Out, name: &str, members: &[M]) -> Result<(), PackError> {
    let rows: usize = members.iter().map(Member::rows).sum();
    let spec = members[0].spec();
    if rows % 4 != 0 {
        // lane_matmul's column pairs and scale pairs
        return Err(PackError::LaneRowsNotFours);
    }
    let w = spec.group * usize::from(spec.bits) / 32;
    let flat = concat_part(members, Part::Weight);
    let wq = if tiled(rows) {
        tile_weight(&flat, rows, members[0].kw(), 32, w)
    } else {
        flat
    };
    out.put(&format!("{name}.wq"), "U32", &[rows, members[0].kw()], wq);
    out.put(
        &format!("{name}.sbt"),
        "BF16",
        &[members[0].groups(), rows, 2],
        pack_scales(members),
    );
    Ok(())
}

/// The stack writer's refusals.
#[derive(Debug, PartialEq)]
pub enum PutError {
    Run(RunError),
    Pack(PackError),
    Widen(crate::pack_widen::Error),
}

impl std::fmt::Display for PutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PutError::Run(e) => e.fmt(f),
            PutError::Pack(e) => e.fmt(f),
            PutError::Widen(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for PutError {}

impl From<RunError> for PutError {
    fn from(e: RunError) -> Self {
        PutError::Run(e)
    }
}

impl From<PackError> for PutError {
    fn from(e: PackError) -> Self {
        PutError::Pack(e)
    }
}

impl From<crate::pack_widen::Error> for PutError {
    fn from(e: crate::pack_widen::Error) -> Self {
        PutError::Widen(e)
    }
}

/// The lane projection: any width but 6/32 adds a `.runs` table, several
/// widths `.rN` per run and `.members` (pack_lane.zig:135 putLane).
///
/// # Errors
/// The stack's grouping, run packing or regrouping refusal; the lane's name
/// is logged with it.
pub fn put_lane(out: &mut Out, name: &str, given: &[Q<'_>]) -> Result<(), PutError> {
    put_stack(out, name, given).inspect_err(|e| eprintln!("lane {name}: {e}"))
}

/// The checkpoint's tensor handles as the widen module's byte view.
fn bridge<'a>(m: &Q<'a>) -> crate::pack::Q<'a> {
    crate::pack::Q {
        w: m.w.data,
        s: m.s.data,
        b: m.b.data,
        rows: m.rows,
        k: m.k,
        kw: m.kw,
        spec: m.spec,
    }
}

fn put_stack(out: &mut Out, name: &str, given: &[Q<'_>]) -> Result<(), PutError> {
    if given.len() > 16 {
        return Err(RunError::TooManyLaneMembers.into());
    }
    let specs: Vec<affine::Spec> = given.iter().map(|m| m.spec).collect();
    let rows: Vec<usize> = given.iter().map(|m| m.rows).collect();
    let mut buf = [Run::default(); 8];
    let runs = runs_of(&specs, &rows, &mut buf)?;
    // run, row within the run, row within the fused output
    let mut place = [[0u32; 3]; 16];
    let mut fused: u32 = 0;
    for (ri, r) in runs.iter().enumerate() {
        // the owned regroups must outlive their views
        let mut regrouped: Vec<crate::pack_widen::Regrouped<'_>> = Vec::new();
        let mut at: u32 = 0;
        for (i, m) in given.iter().enumerate() {
            if (r.members >> i) & 1 == 0 {
                continue;
            }
            regrouped.push(crate::pack_widen::regroup(bridge(m), r.group)?);
            place[i] = [ri as u32, at, 0];
            at += m.rows as u32;
        }
        let storage: Vec<crate::pack::Q<'_>> = regrouped.iter().map(|g| g.q()).collect();
        let run_name = if runs.len() == 1 {
            name.to_owned()
        } else {
            format!("{name}.r{ri}")
        };
        put_run(out, &run_name, &storage)?;
    }
    // the uniform packs keep their bytes
    if runs.len() == 1 && runs[0].bits == 6 && runs[0].group == 32 && tiled(runs[0].rows) {
        return Ok(());
    }
    let table: Vec<u8> = runs
        .iter()
        .flat_map(|r| [r.bits as u32, r.group as u32, r.rows as u32])
        .flat_map(u32::to_ne_bytes)
        .collect();
    out.put(&format!("{name}.runs"), "U32", &[runs.len(), 3], table);
    if runs.len() == 1 {
        return Ok(());
    }
    for (i, m) in given.iter().enumerate() {
        place[i][2] = fused;
        fused += m.rows as u32;
    }
    let members: Vec<u8> = place[..given.len()]
        .iter()
        .flatten()
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    out.put(
        &format!("{name}.members"),
        "U32",
        &[given.len(), 3],
        members,
    );
    Ok(())
}

/// One bit width's members, in member order, at their smallest group: one
/// product, as decode.py's `_stacked` (pack_lane.zig:87 Run).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Run {
    pub bits: u8,
    pub group: usize,
    pub members: u16,
    pub rows: usize,
}

/// The run grouping's refusals (pack_lane.zig:90-100).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunError {
    EmptyLaneStack,
    TooManyLaneMembers,
    TooManyLaneRuns,
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RunError::EmptyLaneStack => "EmptyLaneStack",
            RunError::TooManyLaneMembers => "TooManyLaneMembers",
            RunError::TooManyLaneRuns => "TooManyLaneRuns",
        })
    }
}

impl std::error::Error for RunError {}

/// The lane pipeline's word permutation: rows tiled `nt` at a time, a group's
/// words innermost (pack_lane.zig:31 tileWeight). Upstream aliases `flat` as
/// `u32`; the port reads and writes native-endian words, so the result is the
/// same permutation.
///
/// # Panics
/// When `flat` is not whole words or `rows` does not fill `nt` tiles.
pub fn tile_weight(flat: &[u8], rows: usize, kw: usize, nt: usize, w: usize) -> Vec<u8> {
    assert!(flat.len() % 4 == 0, "a weight is whole u32 words");
    assert!(nt > 0 && rows % nt == 0, "rows fill whole tiles");
    let words: Vec<u32> = flat
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes(c.try_into().expect("4 bytes")))
        .collect();
    let mut out = vec![0u32; words.len()];
    let groups = kw / w;
    for t in 0..rows / nt {
        for g in 0..groups {
            for j in 0..nt {
                for c in 0..w {
                    out[((t * groups + g) * nt + j) * w + c] = words[(t * nt + j) * kw + g * w + c];
                }
            }
        }
    }
    out.iter().flat_map(|word| word.to_ne_bytes()).collect()
}

/// Runs by bit width in first-seen order, adjacent or not, so `split_k(N, K)`
/// sees 0.6.6's N; group 128 reads as 64 (pack_lane.zig:90 runsOf).
///
/// # Errors
/// [`RunError::EmptyLaneStack`] for no members or a row/spec mismatch,
/// [`RunError::TooManyLaneMembers`] past 16, and
/// [`RunError::TooManyLaneRuns`] when `out` cannot hold the runs.
pub fn runs_of<'a>(
    specs: &[affine::Spec],
    rows: &[usize],
    out: &'a mut [Run],
) -> Result<&'a [Run], RunError> {
    if specs.is_empty() || specs.len() != rows.len() {
        return Err(RunError::EmptyLaneStack);
    }
    if specs.len() > 16 {
        return Err(RunError::TooManyLaneMembers);
    }
    let mut n = 0;
    for (i, (spec, row_count)) in specs.iter().zip(rows).enumerate() {
        let bit = 1u16 << i;
        let mut placed = false;
        for run in &mut out[..n] {
            if run.bits != spec.bits {
                continue;
            }
            run.members |= bit;
            run.rows += row_count;
            run.group = run.group.min(spec.group);
            placed = true;
            break;
        }
        if !placed {
            if n == out.len() {
                return Err(RunError::TooManyLaneRuns);
            }
            out[n] = Run {
                bits: spec.bits,
                group: spec.group,
                members: bit,
                rows: *row_count,
            };
            n += 1;
        }
    }
    for run in &mut out[..n] {
        run.group = run.group.min(64);
    }
    Ok(&out[..n])
}

/// Whether a run of `rows` columns is tiled: 32 at a time when they divide,
/// else MLX's layout (pack_lane.zig:113 tiled).
pub fn tiled(rows: usize) -> bool {
    rows % 32 == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(bits: u8, group: usize) -> affine::Spec {
        affine::Spec::init(bits as usize, group).unwrap()
    }

    fn expect_runs(specs: &[affine::Spec], rows: &[usize], want: &[Run]) {
        let mut buf = [Run::default(); 8];
        let runs = runs_of(specs, &rows[..specs.len()], &mut buf).unwrap();
        assert_eq!(runs, want);
    }

    // row counts of q, k, v and index_qk
    const ATT: [usize; 4] = [12288, 512, 512, 640];
    // row counts of in_proj_qkv, z, b and a
    const GDN: [usize; 4] = [10240, 6144, 48, 48];

    /// Upstream's first walk (pack_lane_test.zig:22): members of equal bits
    /// form one run at their smallest group, in first-seen order.
    #[test]
    fn members_of_equal_bits_form_one_run_at_their_smallest_group() {
        // an 8-bit v between 6-bit q, k and index_qk; q, k and index_qk are
        // one product
        expect_runs(
            &[spec(6, 64), spec(6, 64), spec(8, 64), spec(6, 64)],
            &ATT,
            &[
                Run {
                    bits: 6,
                    group: 64,
                    members: 0b1011,
                    rows: 12288 + 512 + 640,
                },
                Run {
                    bits: 8,
                    group: 64,
                    members: 0b0100,
                    rows: 512,
                },
            ],
        );
        // a 6/128 v among 6/64 members is regrouped into the one 6/64 product
        expect_runs(
            &[spec(6, 64), spec(6, 64), spec(6, 128), spec(6, 64)],
            &ATT,
            &[Run {
                bits: 6,
                group: 64,
                members: 0b1111,
                rows: 13952,
            }],
        );
        // GDN inputs: qkv 4/64, z and b 5/128, a 6/64; the 5-bit run is read
        // in groups of 64 on the lane
        expect_runs(
            &[spec(4, 64), spec(5, 128), spec(5, 128), spec(6, 64)],
            &GDN,
            &[
                Run {
                    bits: 4,
                    group: 64,
                    members: 0b0001,
                    rows: 10240,
                },
                Run {
                    bits: 5,
                    group: 64,
                    members: 0b0110,
                    rows: 6192,
                },
                Run {
                    bits: 6,
                    group: 64,
                    members: 0b1000,
                    rows: 48,
                },
            ],
        );
        // equal bits in groups of 32 and 64 share the group of 32
        expect_runs(
            &[spec(4, 64), spec(4, 32)],
            &ATT,
            &[Run {
                bits: 4,
                group: 32,
                members: 0b11,
                rows: 12800,
            }],
        );
        expect_runs(
            &[spec(6, 32), spec(6, 32), spec(6, 32), spec(6, 32)],
            &ATT,
            &[Run {
                bits: 6,
                group: 32,
                members: 0b1111,
                rows: 13952,
            }],
        );
    }

    /// The run grouping's refusals.
    #[test]
    fn the_run_grouping_refuses_empty_wide_and_overflowing_stacks() {
        let mut buf = [Run::default(); 1];
        assert_eq!(
            runs_of(&[], &[], &mut buf).err(),
            Some(RunError::EmptyLaneStack)
        );
        assert_eq!(
            runs_of(&[spec(6, 64)], &[], &mut buf).err(),
            Some(RunError::EmptyLaneStack)
        );
        let sixteen: Vec<affine::Spec> = (0..17).map(|_| spec(6, 64)).collect();
        let rows = vec![1; 17];
        assert_eq!(
            runs_of(&sixteen, &rows, &mut buf).err(),
            Some(RunError::TooManyLaneMembers)
        );
        assert_eq!(
            runs_of(&[spec(6, 64), spec(8, 64)], &[1, 1], &mut buf).err(),
            Some(RunError::TooManyLaneRuns)
        );
    }

    /// The tiling rule (pack_lane_test.zig:88's GDN rows): 32 divides or it
    /// does not.
    #[test]
    fn a_run_tiles_only_when_32_divides_its_rows() {
        assert!(tiled(10240));
        assert!(!tiled(6192));
        assert!(!tiled(48));
    }

    /// The word permutation: a 2x2 word block transposed, group by group.
    #[test]
    fn the_word_permutation_tiles_rows_and_keeps_groups_innermost() {
        let flat: Vec<u8> = [10u32, 11, 12, 13]
            .iter()
            .flat_map(|w| w.to_ne_bytes())
            .collect();
        // rows 2, kw 2, nt 2, w 1: one tile, two groups
        let out = tile_weight(&flat, 2, 2, 2, 1);
        let words: Vec<u32> = out
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(words, [10, 12, 11, 13]);
    }

    /// The port's walk for the pack writer (upstream's own run through
    /// `putLane` is still deferred): one run's words concatenate in member
    /// order and its scale/bias pairs land group-major.
    #[test]
    fn a_run_packs_its_members_words_and_group_major_pairs() {
        use tensorfold_safetensors::DType;
        let a_w = [0x11u8; 64];
        let b_w = [0x22u8; 64];
        let bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_ne_bytes()).collect() };
        // [row, group] scale/bias tables
        let a_s = bytes(&[1, 3, 2, 4]);
        let a_b = bytes(&[10, 30, 20, 40]);
        let b_s = bytes(&[5, 7, 6, 8]);
        let b_b = bytes(&[50, 70, 60, 80]);
        let w_shape = [2usize, 8];
        let s_shape = [2usize, 2];
        fn member<'a>(
            w: &'a [u8],
            s: &'a [u8],
            b: &'a [u8],
            w_shape: &'a [usize],
            s_shape: &'a [usize],
        ) -> Q<'a> {
            Q {
                w: Tensor {
                    dtype: DType::U32,
                    shape: w_shape,
                    data: w,
                },
                s: Tensor {
                    dtype: DType::BF16,
                    shape: s_shape,
                    data: s,
                },
                b: Tensor {
                    dtype: DType::BF16,
                    shape: s_shape,
                    data: b,
                },
                rows: 2,
                k: 64,
                kw: 8,
                spec: affine::Spec::init(4, 32).unwrap(),
            }
        }
        let mut out = Out::init();
        put_run(
            &mut out,
            "L0",
            &[
                member(&a_w, &a_s, &a_b, &w_shape, &s_shape),
                member(&b_w, &b_s, &b_b, &w_shape, &s_shape),
            ],
        )
        .unwrap();
        assert_eq!(out.names, ["L0.wq", "L0.sbt"]);
        assert_eq!(out.dtypes, ["U32", "BF16"]);
        assert_eq!(out.shapes[0], [4, 8]);
        assert_eq!(out.shapes[1], [2, 4, 2]);
        // rows 4 do not tile: the weights concatenate in member order
        assert_eq!(&out.blobs[0][..64], &a_w);
        assert_eq!(&out.blobs[0][64..], &b_w);
        let pairs: Vec<u16> = out.blobs[1]
            .chunks_exact(2)
            .map(|c| u16::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(pairs[..8], [1, 10, 2, 20, 5, 50, 6, 60]);
        assert_eq!(pairs[8..16], [3, 30, 4, 40, 7, 70, 8, 80]);
        // rows not in fours have no lane layout
        let one = member(&a_w, &a_s, &a_b, &w_shape, &s_shape);
        let mut short = Q { rows: 2, ..one };
        short.rows = 2;
        assert_eq!(
            put_run(&mut out, "L1", &[short]),
            Err(PackError::LaneRowsNotFours)
        );
    }

    /// A pack linear of `rows` by `k` at `bits`/`group`, its bytes seeded
    /// (upstream's synthetic in the widen test).
    fn synthetic(seed: u8, rows: usize, k: usize, bits: u8, group: usize) -> Q<'static> {
        use tensorfold_safetensors::DType;
        let kw = k * usize::from(bits) / 32;
        let kg = k / group;
        let words: &'static [u8] = Box::leak(
            (0..rows * kw * 4)
                .map(|i| seed.wrapping_add(i as u8))
                .collect::<Vec<u8>>()
                .into_boxed_slice(),
        );
        let table = |base: u16| -> &'static [u8] {
            Box::leak(
                (0..rows * kg)
                    .flat_map(|i| (base + i as u16).to_ne_bytes())
                    .collect::<Vec<u8>>()
                    .into_boxed_slice(),
            )
        };
        let w_shape: &'static [usize] = Box::leak(vec![rows, kw].into_boxed_slice());
        let t_shape: &'static [usize] = Box::leak(vec![rows, kg].into_boxed_slice());
        Q {
            w: Tensor {
                dtype: DType::U32,
                shape: w_shape,
                data: words,
            },
            s: Tensor {
                dtype: DType::BF16,
                shape: t_shape,
                data: table(seed as u16),
            },
            b: Tensor {
                dtype: DType::BF16,
                shape: t_shape,
                data: table(1000 + seed as u16),
            },
            rows,
            k,
            kw,
            spec: affine::Spec::init(bits as usize, group).unwrap(),
        }
    }

    /// Upstream's second stack walk (pack_lane_test.zig:50): a stack of
    /// several widths writes a pack per run with its rows' places, and a
    /// regrouped one keeps the plain names.
    #[test]
    fn a_stack_of_several_widths_writes_a_pack_per_run_with_its_rows_places() {
        let widths = [(4u8, 64usize), (5, 128), (5, 128), (6, 64)];
        let members: Vec<Q> = GDN
            .iter()
            .zip(widths)
            .enumerate()
            .map(|(i, (rows, (bits, group)))| synthetic(20 + i as u8, *rows, 256, bits, group))
            .collect();
        let mut out = Out::init();
        put_lane(&mut out, "L21.gdn.in", &members).unwrap();
        let find =
            |out: &Out, name: &str| -> usize { out.names.iter().position(|n| n == name).unwrap() };
        let words = |blob: &[u8]| -> Vec<u32> {
            blob.chunks_exact(4)
                .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(
            words(&out.blobs[find(&out, "L21.gdn.in.runs")]),
            [4, 64, 10240, 5, 64, 6192, 6, 64, 48]
        );
        // the ragged 5-bit run is z then b row by row, and the 48-row a is its
        // own bytes
        let r1 = &out.blobs[find(&out, "L21.gdn.in.r1.wq")];
        assert_eq!(&r1[..members[1].w.data.len()], members[1].w.data);
        assert_eq!(&r1[members[1].w.data.len()..], members[2].w.data);
        assert_eq!(
            out.blobs[find(&out, "L21.gdn.in.r2.wq")].as_slice(),
            members[3].w.data
        );
        assert_eq!(
            words(&out.blobs[find(&out, "L21.gdn.in.members")]),
            [0, 0, 0, 1, 0, 10240, 1, 6144, 16384, 2, 0, 16432]
        );
        // a 6/32 lane whose rows don't tile carries its table, so it is never
        // read as a tiled uniform lane
        put_lane(&mut out, "L0.gdn.out", &[synthetic(30, 48, 256, 6, 32)]).unwrap();
        assert!(out.names.iter().any(|n| n == "L0.gdn.out.runs"));
    }
}
