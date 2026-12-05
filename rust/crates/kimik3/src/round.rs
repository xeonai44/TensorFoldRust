//! A round of mixed rows (several streams' windows and prompt chunks) and
//! its activation buffers.
//!
//! Port of `zig/src/families/kimi_k3/round.zig` (125 lines) — the round's
//! scratch slab and the segments' layout. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Device, MTLResourceOptions};

use crate::config::Config;
use crate::kernels::{self, KdaRow, MlaRow, SEG_COMMIT};
use crate::state::State;
use crate::store::Ref;

/// Why a round refused (upstream round.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    RoundTooLarge,
    WindowTooLarge,
    ContextFull,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::RoundTooLarge => "the round's rows do not fit the scratch",
            Error::WindowTooLarge => "a drafted window does not fit the log",
            Error::ContextFull => "a stream's context is full",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// One stream's rows in a round: a drafted window (logged, rolled back by
/// `kept`) or a prompt chunk (`commit`) (upstream round.zig:6  Segment).
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub slot: u32,
    pub rows: u32,
    pub commit: bool,
}

fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

/// Activations for up to `rows_max` rows (32-row tiles for the MMA
/// kernels); shared and untracked buffers (upstream round.zig:9  Scratch).
pub struct Scratch {
    pub rows_max: u32,
    pub rows: u32,
    pub nseg: u32,
    pub ids: Buffer,
    pub kseg: Buffer,
    pub mrows: Buffer,
    pub prefix: Buffer,
    pub blocks: Buffer,
    pub xin: Buffer,
    pub delta: Buffer,
    pub proj: Buffer,
    pub fa: Buffer,
    pub f: Buffer,
    pub braw: Buffer,
    pub g2: Buffer,
    pub y: Buffer,
    pub qa: Buffer,
    pub qan: Buffer,
    pub q: Buffer,
    pub kv: Buffer,
    pub qlat: Buffer,
    pub partial: Buffer,
    pub olat: Buffer,
    pub rlogits: Buffer,
    pub tids: Buffer,
    pub tw: Buffer,
    pub slots: Buffer,
    pub nslots: Buffer,
    pub pairs: Buffer,
    pub where_: Buffer,
    pub lat: Buffer,
    pub act: Buffer,
    pub xout: Buffer,
    pub ysum: Buffer,
    pub ynorm: Buffer,
    pub up: Buffer,
    pub sact: Buffer,
    pub sh: Buffer,
    pub dact: Buffer,
    pub logits: Buffer,
    pub tokens: Buffer,
    pub part: Buffer,
}

impl Scratch {
    pub fn init(device: &Device, c: &Config, rows_max: u32) -> Result<Scratch, Error> {
        let r = rows_max.div_ceil(32) as usize * 32;
        let h = c.hidden as usize;
        let w = c.kda_width() as usize;
        let p = r * c.topk as usize;
        let heads = c.mla_heads as usize;
        let kda_dim = c.kda_dim as usize;
        let bytes_of = |name: &str| -> usize {
            match name {
                "ids" => r * 4,
                "kseg" => r * std::mem::size_of::<KdaRow>(),
                "mrows" => r * std::mem::size_of::<MlaRow>(),
                "prefix" => r * h * 2,
                "blocks" => (c.layers / c.block + 2) as usize * r * h * 2,
                "xin" => r * h * 2,
                "delta" => r * h * 2,
                "proj" => r * 3 * w * 2,
                "fa" => r * kda_dim * 2,
                "f" => r * w * 2,
                "braw" => r * c.kda_heads as usize * 2,
                "g2" => r * w.max(heads * c.v_dim as usize) * 2,
                "y" => r * w.max(heads * c.v_dim as usize) * 2,
                "qa" => r * c.q_lora as usize * 2,
                "qan" => r * c.q_lora as usize * 2,
                "q" => r * heads * c.q_head() as usize * 2,
                "kv" => r * (c.kv_lora + c.rope) as usize * 2,
                "qlat" => r * heads * c.kv_lora as usize * 4,
                "partial" => r * heads * kernels::MLA_SPLITS as usize * (c.kv_lora + 2) as usize * 4,
                "olat" => r * heads * c.kv_lora as usize * 4,
                "rlogits" => r * c.experts as usize * 4,
                "tids" => p * 4,
                "tw" => p * 4,
                "slots" => c.experts as usize * 3 * 4,
                "nslots" => 16,
                "pairs" => p * 4,
                "where" => p * 4,
                "lat" => r * c.latent as usize * 2,
                "act" => p * c.moe_inter as usize * 2,
                "xout" => p * c.latent as usize * 2,
                "ysum" => r * c.latent as usize * 2,
                "ynorm" => r * c.latent as usize * 2,
                "up" => r * h * 2,
                "sact" => r * c.shared_inter as usize * 2,
                "sh" => r * h * 2,
                "dact" => r * c.dense_inter as usize * 2,
                "logits" => r * c.vocab as usize * 2,
                "tokens" => r * 4,
                "part" => kernels::part_floats(rows_max) * 4,
                _ => unreachable!("the sizes name every buffer"),
            }
        };
        Ok(Scratch {
            rows_max,
            rows: 0,
            nseg: 0,
            ids: device.buffer_with_options(bytes_of("ids").max(16), options()),
            kseg: device.buffer_with_options(bytes_of("kseg").max(16), options()),
            mrows: device.buffer_with_options(bytes_of("mrows").max(16), options()),
            prefix: device.buffer_with_options(bytes_of("prefix").max(16), options()),
            blocks: device.buffer_with_options(bytes_of("blocks").max(16), options()),
            xin: device.buffer_with_options(bytes_of("xin").max(16), options()),
            delta: device.buffer_with_options(bytes_of("delta").max(16), options()),
            proj: device.buffer_with_options(bytes_of("proj").max(16), options()),
            fa: device.buffer_with_options(bytes_of("fa").max(16), options()),
            f: device.buffer_with_options(bytes_of("f").max(16), options()),
            braw: device.buffer_with_options(bytes_of("braw").max(16), options()),
            g2: device.buffer_with_options(bytes_of("g2").max(16), options()),
            y: device.buffer_with_options(bytes_of("y").max(16), options()),
            qa: device.buffer_with_options(bytes_of("qa").max(16), options()),
            qan: device.buffer_with_options(bytes_of("qan").max(16), options()),
            q: device.buffer_with_options(bytes_of("q").max(16), options()),
            kv: device.buffer_with_options(bytes_of("kv").max(16), options()),
            qlat: device.buffer_with_options(bytes_of("qlat").max(16), options()),
            partial: device.buffer_with_options(bytes_of("partial").max(16), options()),
            olat: device.buffer_with_options(bytes_of("olat").max(16), options()),
            rlogits: device.buffer_with_options(bytes_of("rlogits").max(16), options()),
            tids: device.buffer_with_options(bytes_of("tids").max(16), options()),
            tw: device.buffer_with_options(bytes_of("tw").max(16), options()),
            slots: device.buffer_with_options(bytes_of("slots").max(16), options()),
            nslots: device.buffer_with_options(bytes_of("nslots").max(16), options()),
            pairs: device.buffer_with_options(bytes_of("pairs").max(16), options()),
            where_: device.buffer_with_options(bytes_of("where").max(16), options()),
            lat: device.buffer_with_options(bytes_of("lat").max(16), options()),
            act: device.buffer_with_options(bytes_of("act").max(16), options()),
            xout: device.buffer_with_options(bytes_of("xout").max(16), options()),
            ysum: device.buffer_with_options(bytes_of("ysum").max(16), options()),
            ynorm: device.buffer_with_options(bytes_of("ynorm").max(16), options()),
            up: device.buffer_with_options(bytes_of("up").max(16), options()),
            sact: device.buffer_with_options(bytes_of("sact").max(16), options()),
            sh: device.buffer_with_options(bytes_of("sh").max(16), options()),
            dact: device.buffer_with_options(bytes_of("dact").max(16), options()),
            logits: device.buffer_with_options(bytes_of("logits").max(16), options()),
            tokens: device.buffer_with_options(bytes_of("tokens").max(16), options()),
            part: device.buffer_with_options(bytes_of("part").max(16), options()),
        })
    }

    /// Lay out a round: tokens in segment order, each segment's KDA record
    /// and each row's MLA slot and position (upstream round.zig:100
    /// load).
    pub fn load(
        &mut self,
        state: &State,
        segs: &[Segment],
        tokens: &[u32],
    ) -> Result<(), Error> {
        let mut rows = 0u32;
        for g in segs {
            rows += g.rows;
        }
        if rows as usize != tokens.len() || rows > self.rows_max {
            return Err(Error::RoundTooLarge);
        }
        self.ids.bytes_mut()[..rows as usize * 4].copy_from_slice(by_u32(tokens));
        let kseg: &mut [KdaRow] = unsafe {
            std::slice::from_raw_parts_mut(
                self.kseg.bytes_mut().as_mut_ptr() as *mut KdaRow,
                segs.len(),
            )
        };
        let mrows: &mut [MlaRow] = unsafe {
            std::slice::from_raw_parts_mut(
                self.mrows.bytes_mut().as_mut_ptr() as *mut MlaRow,
                rows as usize,
            )
        };
        let mut first = 0u32;
        for (j, g) in segs.iter().enumerate() {
            let st = state.streams[g.slot as usize];
            if !g.commit && g.rows > state.limits.log_rows {
                return Err(Error::WindowTooLarge);
            }
            if st.pos + g.rows > state.limits.max_ctx {
                return Err(Error::ContextFull);
            }
            kseg[j] = KdaRow {
                first,
                rows: g.rows,
                kept: st.kept,
                flags: if g.commit { SEG_COMMIT } else { 0 },
                slot: g.slot,
            };
            for r in 0..g.rows {
                mrows[first as usize + r as usize] = MlaRow {
                    slot: g.slot,
                    pos: st.pos + r,
                };
            }
            first += g.rows;
        }
        self.rows = rows;
        self.nseg = segs.len() as u32;
        Ok(())
    }

    /// A buffer's whole-buffer ref (upstream round.zig:122  ref — the
    /// port's callers name the fields directly through `ref_of`).
    pub fn ref_of(&self, buf: &Buffer) -> Ref {
        Ref { buf: buf.clone(), off: 0 }
    }
}

fn by_u32(slice: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}
