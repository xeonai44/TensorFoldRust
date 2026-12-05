//! GLM-5.3-Flash's dev-time checks on a loaded engine: captures, traces,
//! teacher forcing and knock-out profiles.
//!
//! Port of `zig/src/families/glm/checks.zig` (226 lines) — the CLI's dev
//! tools over the engine. macOS-gated (the engine is).

#![cfg(target_os = "macos")]

use std::io::Write;

use tensorfold_core::affine_mm;
use crate::engine::{Engine, Error};
use crate::forward::{self, Class, Part};
use crate::mtp;
use crate::prompt as prompt_mod;
use crate::state;

/// The checks' refusals over the engine's (upstream checks.zig's error
/// set).
#[derive(Debug)]
pub enum CheckError {
    Engine(Error),
    OpenFailed,
    WriteFailed,
    NoPromptPath,
    NotKda,
}

impl std::fmt::Display for CheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CheckError::Engine(e) => write!(f, "engine: {e}"),
            CheckError::OpenFailed => write!(f, "the capture file refused to open"),
            CheckError::WriteFailed => write!(f, "the capture file refused the bytes"),
            CheckError::NoPromptPath => write!(f, "the engine has no prompt path"),
            CheckError::NotKda => write!(f, "layer 0's attention is not KDA"),
        }
    }
}

impl std::error::Error for CheckError {}

impl From<Error> for CheckError {
    fn from(e: Error) -> Self {
        CheckError::Engine(e)
    }
}

type StdResult<T> = std::result::Result<T, CheckError>;

/// The first window of `prompt`: each sublayer's input and output, then the
/// logits, raw bf16 in glm_ref.py's order (upstream checks.zig:9 capture).
pub fn capture(e: &Engine, prompt: &[u32], path: &str) -> StdResult<()> {
    let c = &e.c;
    tensorfold_metal::pool(|| {
        let n: u32 = (prompt.len() as u32).min(state::MAX_ROWS as u32);
        e.sync();
        unsafe {
            e.reset_state();
            e.u32s_mut(e.prompt_ids(), n as usize).copy_from_slice(&prompt[..n as usize]);
        }
        let plane = n as usize * c.hidden as usize * 2;
        let bytes = plane * (2 + 4 * c.run as usize) + n as usize * c.vocab as usize * 2;
        let dump = e.arena().buffer(bytes);
        let mut x = e.ctx();
        x.dump = Some(dump);
        x.dump_at = 0;
        let (b, enc) = e.begin();
        forward::backbone(&mut x, &enc, e.prompt_ids(), n, 0);
        forward::head(
            &x,
            &enc,
            e.sc().hidden,
            dump.at(x.dump_at),
            e.sc().picks,
            n,
        );
        e.finish(b)?;
        e.flip_kda();
        write_ref(dump, bytes, path)?;
        eprintln!("captured {n} rows ({bytes} bytes) in {path}");
        Ok(())
    })
}

/// Each call of a plain reply (prompt windows, then `steps` rows of
/// `reply`), sublayer by sublayer: glm_ref.py --trace's twin (upstream
/// checks.zig:35  trace).
pub fn trace(
    e: &Engine,
    prompt: &[u32],
    reply: &[u32],
    steps: usize,
    path: &str,
) -> StdResult<()> {
    let c = &e.c;
    tensorfold_metal::pool(|| {
        let p: u32 = prompt.len() as u32;
        let total: u32 = p + (steps.min(reply.len())) as u32;
        if total as usize + 1 > e.s().cap as usize {
            return Err(Error::ContextFull.into());
        }
        e.sync();
        unsafe {
            e.reset_state();
            e.u32s_mut(e.prompt_ids(), p as usize).copy_from_slice(prompt);
            e.u32s_mut(e.prompt_ids().at(p as usize * 4), (total - p) as usize)
                .copy_from_slice(&reply[..(total - p) as usize]);
        }
        let most = state::MAX_ROWS * c.hidden as usize * 2 * (2 + 4 * c.run as usize)
            + state::MAX_ROWS * c.vocab as usize * 2;
        let dump = e.arena().buffer(most);
        let mut x = e.ctx();
        let mut at: u32 = 0;
        let mut calls: usize = 0;
        while at < total {
            let n: u32 = if at < p {
                (state::MAX_ROWS as u32).min(p - at)
            } else {
                1
            };
            x.dump = Some(dump);
            x.dump_at = 0;
            let (b, enc) = e.begin();
            forward::backbone(&mut x, &enc, e.prompt_ids().at(at as usize * 4), n, at);
            forward::head(
                &x,
                &enc,
                e.sc().hidden,
                dump.at(x.dump_at),
                e.sc().picks,
                n,
            );
            e.finish(b)?;
            e.flip_kda();
            let bytes = x.dump_at + n as usize * c.vocab as usize * 2;
            write_ref(dump, bytes, path)?;
            at += n;
            calls += 1;
        }
        eprintln!(
            "traced {calls} calls ({} prompt rows, {} steps) in {path}",
            prompt.len(),
            total - p
        );
        Ok(())
    })
}

/// Teacher-forced agreement: the greedy picks with `reply`'s tokens fed
/// back; how many equal them, the first that differs (upstream checks.zig
/// :62  forced).
pub fn forced(
    e: &Engine,
    prompt: &[u32],
    reply: &[u32],
) -> StdResult<(usize, Option<usize>)> {
    let c = &e.c;
    tensorfold_metal::pool(|| {
        let p: u32 = prompt.len() as u32;
        if reply.is_empty() {
            return Ok((0, None));
        }
        let total: u32 = p + (reply.len() - 1) as u32;
        if total as usize + 1 > e.s().cap as usize {
            return Err(Error::ContextFull.into());
        }
        e.sync();
        unsafe {
            e.reset_state();
            e.u32s_mut(e.prompt_ids(), p as usize).copy_from_slice(prompt);
            e.u32s_mut(e.prompt_ids().at(p as usize * 4), (total - p) as usize)
                .copy_from_slice(&reply[..(total - p) as usize]);
        }
        let mut x = e.ctx();
        let mut at: u32 = 0;
        let mut same: usize = 0;
        let mut first: Option<usize> = None;
        while at < total {
            let n: u32 = if at < p {
                (state::MAX_ROWS as u32).min(p - at)
            } else {
                1
            };
            let (b, enc) = e.begin();
            forward::backbone(&mut x, &enc, e.prompt_ids().at(at as usize * 4), n, at);
            forward::head(
                &x,
                &enc,
                e.sc().hidden.at((n as usize - 1) * c.hidden as usize * 2),
                e.sc().logits,
                e.sc().picks,
                1,
            );
            e.finish(b)?;
            e.flip_kda();
            at += n;
            if at >= p {
                // this call's last row predicts reply[at - P]
                let i = (at - p) as usize;
                let pick = unsafe { e.u32s(e.sc().picks, 1)[0] };
                if pick == reply[i] {
                    same += 1;
                } else if first.is_none() {
                    first = Some(i);
                }
            }
        }
        Ok((same, first))
    })
}

/// Knock-out profile: a `depth`-draft round replayed `reps` times with each
/// launch class left out in turn, by median GPU time (upstream checks.zig
/// :87  profile).
pub fn profile(
    e: &Engine,
    depth: u32,
    reps: usize,
    only: bool,
    parts: bool,
) -> StdResult<()> {
    let c = &e.c;
    let d_cap = state::MAX_ROWS as u32 - 1;
    let d: u32 = if !e.has_mtp() {
        0
    } else {
        depth.min(d_cap)
    };
    // a copy window's rows, without the MTP head
    let wide = std::env::var("GLM_PROFILE_ROWS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1);
    let r = if d == 0 {
        wide.clamp(1, state::MAX_ROWS as u32)
    } else {
        d + 1
    };
    tensorfold_metal::pool(|| {
        if e.s().pos + r + 1 > e.s().cap {
            return Err(Error::ContextFull.into());
        }
        e.sync();
        let ids = unsafe { e.u32s_mut(e.sc().ids, r as usize) };
        for (i, t) in ids.iter_mut().enumerate() {
            *t = (1000 + 37 * i) as u32;
        }
        let n_class = if parts {
            Part::NAMES.len()
        } else {
            Class::NAMES.len()
        };
        let mut masks_buf = [0u32; 34];
        for i in 0..n_class {
            masks_buf[i + 1] = 1u32 << i;
        }
        masks_buf[n_class + 1] = 0xffff_ffff; // every class left out: what remains
        let masks = &masks_buf[..n_class + 2];
        let mut times = vec![0f64; reps];
        let mut full = 0f64;
        let all: u32 = (1u32 << n_class) - 1;
        for (mi, &mask) in masks.iter().enumerate() {
            let mut x = e.ctx();
            let m = if mask == 0xffff_ffff {
                all
            } else if only && mask != 0 {
                all & !mask
            } else {
                mask
            };
            if parts {
                x.pskip = m;
            } else {
                x.skip = m;
            }
            for rep in 0..reps + 1 {
                let (b, enc) = e.begin();
                if d > 0 && x.skip & Class::MTP == 0 {
                    mtp::run(
                        &mut x,
                        &enc,
                        e.sc().hidden,
                        e.sc().picks,
                        r,
                        e.s().mtp_pos,
                        Some(e.sc().ids.at(4)),
                    );
                    for j in 1..d {
                        mtp::chain(
                            &mut x,
                            &enc,
                            if j == 1 {
                                e.sc().m_x.at((r as usize - 1) * c.hidden as usize * 2)
                            } else {
                                e.sc().m_x
                            },
                            e.sc().ids.at(j as usize * 4),
                            e.s().mtp_pos + r + j - 1,
                            e.sc().ids.at((j as usize + 1) * 4),
                        );
                    }
                }
                forward::backbone(&mut x, &enc, e.sc().ids, r, e.s().pos);
                forward::head(&x, &enc, e.sc().hidden, e.sc().logits, e.sc().picks, r);
                e.finish(b)?;
                if rep > 0 {
                    // the first run warms the class's state
                    let span = e.gpu_span();
                    times[rep - 1] = (span.1 - span.0) * 1e3;
                }
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times[reps / 2];
            if mi == 0 {
                full = med;
            }
            let name = if mask == 0 {
                if mi == 0 {
                    "full"
                } else {
                    "full again"
                }
            } else if mask == 0xffff_ffff {
                "none"
            } else if parts {
                Part::NAMES[mask.trailing_zeros() as usize]
            } else {
                Class::NAMES[mask.trailing_zeros() as usize]
            };
            let newline = if mask == 0 || only || mask == 0xffff_ffff {
                "\n"
            } else {
                ""
            };
            eprintln!(
                "profile {r} rows{}: {name:<10} {med:7.3} ms (min {:.3}, max {:.3}){newline}",
                if only { " only" } else { "" },
                times[0],
                times[reps - 1],
            );
            if mask != 0 && !only && mask != 0xffff_ffff {
                eprintln!(
                    "  class {:6.3} ms {:5.1}%",
                    full - med,
                    100.0 * (full - med) / full
                );
            }
        }
        Ok(())
    })
}

/// The chunk path's matmul against the decode's row kernel on layer 0's
/// real KDA in-projection input: the share that differs (upstream
/// checks.zig:158  checkMatmul).
pub fn check_matmul(e: &Engine, prompt: &[u32]) -> StdResult<()> {
    let pr = match e.pr_opt() {
        Some(pr) => pr,
        None => return Err(CheckError::NoPromptPath),
    };
    let rows: u32 = (prompt.len() as u32).min(state::MAX_ROWS as u32);
    let layer = &e.w().layers[0];
    let a = match &layer.attn {
        crate::weights::Attn::Kda(a) => a,
        crate::weights::Attn::Mla(_) => return Err(CheckError::NotKda),
    };
    tensorfold_metal::pool(|| {
        e.sync();
        unsafe {
            e.reset_state();
            e.u32s_mut(e.prompt_ids(), rows as usize).copy_from_slice(&prompt[..rows as usize]);
        }
        let n = a.in_proj.n;
        let out = e.arena().buffer(rows as usize * n as usize * 2);
        let mut x = e.ctx();
        let (b, enc) = e.begin();
        forward::embed(&mut x, &enc, e.prompt_ids(), rows);
        forward::boundary(
            &mut x,
            &enc,
            rows,
            false,
            layer.hc.map(|h| h[0]),
            Some(layer.in_norm),
        );
        forward::qmv(&x, &enc, &x.k.qmv_kda_in, e.sc().normed, a.in_proj, out, rows);
        affine_mm::row_sums(
            &enc,
            &x.k.mm_bf16,
            64,
            e.sc().normed,
            pr.sums,
            rows,
            a.in_proj.k,
        );
        affine_mm::dense(
            &enc,
            &x.k.mm_bf16,
            e.sc().normed,
            pr.sums,
            affine_mm::Quant {
                w: a.in_proj.w,
                s: a.in_proj.s,
                b: a.in_proj.b,
                n: a.in_proj.n,
                k: a.in_proj.k,
            },
            pr.proj,
            rows,
        );
        e.finish(b)?;
        let want = bf16_of(out, rows as usize * n as usize);
        let got = bf16_of(pr.proj, rows as usize * n as usize);
        let mut differ: usize = 0;
        let mut worst: i32 = 0;
        for i in 0..rows as usize * n as usize {
            if want[i] != got[i] {
                differ += 1;
                let d = (want[i] as i16 as i32) - (got[i] as i16 as i32);
                worst = worst.max(d.abs());
            }
        }
        eprintln!(
            "matmul check (layer 0 KDA in-projection, {rows} rows x {n}): {differ} of {} bf16 outputs differ ({:.3}%), at most {worst} steps",
            rows as usize * n as usize,
            100.0 * differ as f64 / (rows as usize * n as usize) as f64,
        );
        Ok(())
    })
}

/// A prompt chunk's GPU time by class (median of `reps`): whole, then each
/// class left out (alone with `only`); a pair runs it together (upstream
/// checks.zig:190  profilePrompt).
pub fn profile_prompt(
    e: &Engine,
    prompt: &[u32],
    reps: usize,
    only: bool,
    parts: bool,
) -> StdResult<()> {
    let pr = match e.pr_opt() {
        Some(pr) => pr,
        None => return Err(CheckError::NoPromptPath),
    };
    let rows: u32 = (prompt.len() as u32).min(pr.rows);
    if rows as usize + 1 > e.s().cap as usize {
        return Err(Error::ContextFull.into());
    }
    tensorfold_metal::pool(|| {
        e.sync();
        unsafe {
            e.u32s_mut(e.prompt_ids(), rows as usize).copy_from_slice(&prompt[..rows as usize]);
        }
        let classes: Vec<u32> = if parts {
            vec![
                Part::bit("mla_proj"),
                Part::bit("mla_cache"),
                Part::bit("mla_absorb"),
                Part::bit("mla_select"),
                Part::bit("mla_attn"),
                Part::bit("mla_unabs"),
                Part::bit("mla_out"),
                Part::bit("kda_in"),
                Part::bit("kda_pre"),
                Part::bit("kda_scan"),
                Part::bit("kda_post"),
                Part::bit("kda_out"),
            ]
        } else {
            vec![
                Class::HC,
                Class::KDA,
                Class::MLA,
                Class::DENSE,
                Class::ROUTE,
                Class::ROUTED,
                Class::SHARED,
                Class::EXCHANGE,
                Class::COMBINE,
                Class::ENDS,
                0,
                0,
            ]
        };
        let mut all: u32 = 0;
        for &m in &classes {
            all |= m;
        }
        let mut times = vec![0f64; reps];
        let mut full = 0f64;
        for mi in 0..classes.len() + 3 {
            let mask: u32 = if mi == 0 || mi == classes.len() + 2 {
                0
            } else if mi == classes.len() + 1 {
                all
            } else {
                classes[mi - 1]
            };
            if mask == 0 && mi > 0 && mi <= classes.len() {
                continue;
            }
            let mut x = e.ctx();
            x.sc = &pr.streams;
            let m = if mask == all {
                all
            } else if only && mask != 0 {
                all & !mask
            } else {
                mask
            };
            if parts {
                x.pskip = m;
            } else {
                x.skip = m;
            }
            for rep in 0..reps + 1 {
                e.reset_state();
                let (b, enc) = e.begin();
                prompt_mod::backbone(pr, &mut x, &enc, e.prompt_ids(), rows, 0);
                e.finish(b)?;
                if rep > 0 {
                    let span = e.gpu_span();
                    times[rep - 1] = (span.1 - span.0) * 1e3;
                }
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times[reps / 2];
            if mi == 0 {
                full = med;
            }
            let name = if mask == 0 {
                if mi == 0 {
                    "full"
                } else {
                    "full again"
                }
            } else if mask == all {
                "none"
            } else if parts {
                Part::NAMES[mask.trailing_zeros() as usize]
            } else {
                Class::NAMES[mask.trailing_zeros() as usize]
            };
            let newline = if mask == 0 || only || mask == all {
                "\n"
            } else {
                ""
            };
            eprintln!(
                "prompt profile {rows} rows{}: {name:<10} {med:9.2} ms (min {:.2}, max {:.2}){newline}",
                if only { " only" } else { "" },
                times[0],
                times[reps - 1],
            );
            if mask != 0 && !only && mask != all {
                eprintln!(
                    "  class {:8.2} ms {:5.1}%",
                    full - med,
                    100.0 * (full - med) / full
                );
            }
        }
        Ok(())
    })
}

/// A ref's first `n` bf16 values (upstream's typed pointer walks).
fn bf16_of(r: tensorfold_core::moe_route::Ref<'_>, n: usize) -> Vec<u16> {
    r.buf.bytes()[r.off..][..n * 2]
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

/// The ref's bytes to a file (upstream's fopen/fwrite).
fn write_ref(
    r: tensorfold_core::moe_route::Ref<'_>,
    bytes: usize,
    path: &str,
) -> StdResult<()> {
    let mut file = std::fs::File::create(path).map_err(|_| CheckError::OpenFailed)?;
    file.write_all(&r.buf.bytes()[r.off..][..bytes])
        .map_err(|_| CheckError::WriteFailed)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Reason, Quiet};

    /// The checks over the synthetic engine: a capture's byte count exact,
    /// and the teacher-forced agreement's shape (upstream's dev tools, live
    /// on the real kernels over the zero checkpoint).
    #[test]
    fn the_checks_run_over_the_synthetic_engine() {
        use tensorfold_metal::Gpu;
        if Gpu::open().is_none() {
            eprintln!("no gpu; the checks test skips");
            return;
        }
        let _env = crate::test_checkpoint::env_lock();
        let c_dir = std::env::temp_dir().join(format!("glm-checks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&c_dir);
        let dir_c = crate::config::Config::default();
        crate::test_checkpoint::write_checkpoint(&c_dir, &crate::test_checkpoint::tensors_for(&dir_c, None, None));
        crate::test_checkpoint::write_config(&c_dir, &dir_c);
        tensorfold_core::paced_read::set_wait_limit_ms(0);
        // Safety: the env edits happen on the test's thread before the load.
        unsafe {
            std::env::set_var("GLM_LAYERS", "2");
            for key in ["GLM_EP", "GLM_RESIDENCY", "GLM_DRY", "GLM_MTP", "GLM_PROMPT", "GLM_CHUNK"] {
                std::env::remove_var(key);
            }
        }
        let e = Engine::load(c_dir.to_str().unwrap(), 512).unwrap();
        let prompt: Vec<u32> = (0..16u32).collect();
        // the capture's bytes: each sublayer's input and output, then the
        // logits (the exact plane walk upstream's bytes count)
        let n: u32 = prompt.len() as u32;
        let bytes = n as usize * e.c.hidden as usize * 2 * (2 + 4 * e.c.run as usize)
            + n as usize * e.c.vocab as usize * 2;
        let path = std::env::temp_dir().join(format!("glm-capture-{}.bin", std::process::id()));
        capture(&e, &prompt, path.to_str().unwrap()).unwrap();
        assert_eq!(
            bytes,
            std::fs::metadata(&path).unwrap().len() as usize,
            "the capture's plane walk names every byte"
        );
        let _ = std::fs::remove_file(&path);
        // teacher forcing over the zero checkpoint: first None iff every
        // pick matched (the loop's own invariant)
        let reply: Vec<u32> = (16..24u32).collect();
        let (same, first) = forced(&e, &prompt, &reply).unwrap();
        assert!(same < reply.len());
        if first.is_none() {
            assert_eq!(reply.len() - 1, same);
        }
        // and the engine still generates (the checks left the state whole)
        let mut out = Quiet;
        let res = e.generate(&prompt, 4, &[], 0, &mut out).unwrap();
        assert_eq!(Some(Reason::Length), res.reason);
        let _ = std::fs::remove_dir_all(&c_dir);
        // Safety: the test's own env edit, undone.
        unsafe {
            std::env::remove_var("GLM_LAYERS");
        }
    }
}
