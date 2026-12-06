//! One greedy stream without drafts over rendered ids: prompts in chunks of
//! up to 128 rows, windows of 16. The Runner and its GPU frame are the
//! decode-round tranches; this module carries the session's host half —
//! the argmax/top-two selection contracts and the fingerprint's shape —
//! testable with no GPU.
//!
//! Port of `zig/src/families/qwen27/session.zig` (125 lines) — the
//! Session over the decode round's runner (macOS-gated) plus the parts the
//! GPU runner does not own.

/// Why a selection refused (upstream session.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadLogits,
    NonfiniteLogits,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadLogits => "the logits are empty or too long",
            Error::NonfiniteLogits => "the logits carry a nonfinite score",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// BF16 head matches the Python row backend; ties choose the lowest token
/// ID (upstream session.zig:87  argmax).
pub fn argmax(values: &[u16]) -> Result<u32, Error> {
    if values.is_empty() || values.len() > u32::MAX as usize {
        return Err(Error::BadLogits);
    }
    let mut best = f32::NEG_INFINITY;
    let mut id = 0u32;
    for (i, &bits) in values.iter().enumerate() {
        let v = f32::from_bits((bits as u32) << 16);
        if !v.is_finite() {
            return Err(Error::NonfiniteLogits);
        }
        if v > best {
            best = v;
            id = i as u32;
        }
    }
    Ok(id)
}

/// Greedy BF16 selection directly over little-endian bytes, without a word vector.
/// The comparison, nonfinite refusal, and lowest-ID tie rule match [`argmax`].
pub fn argmax_le_bytes(bytes: &[u8], width: usize) -> Result<u32, Error> {
    if width == 0 || width > u32::MAX as usize || bytes.len() < width * 2 {
        return Err(Error::BadLogits);
    }
    let mut best = f32::NEG_INFINITY;
    let mut id = 0u32;
    for (i, pair) in bytes[..width * 2].chunks_exact(2).enumerate() {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        let value = f32::from_bits((bits as u32) << 16);
        if !value.is_finite() {
            return Err(Error::NonfiniteLogits);
        }
        if value > best {
            best = value;
            id = i as u32;
        }
    }
    Ok(id)
}

/// The top two (upstream session.zig:107  TopTwo).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopTwo {
    pub ids: [u32; 2],
    pub logits: [f32; 2],
}

/// The top two logits, first-ID ties retained (upstream session.zig:109
/// topTwo).
pub fn top_two(values: &[u16]) -> Result<TopTwo, Error> {
    if values.len() < 2 || values.len() > u32::MAX as usize {
        return Err(Error::BadLogits);
    }
    let mut result = TopTwo { ids: [0, 1], logits: [f32::NEG_INFINITY; 2] };
    for (i, &bits) in values.iter().enumerate() {
        let value = f32::from_bits((bits as u32) << 16);
        if !value.is_finite() {
            return Err(Error::NonfiniteLogits);
        }
        if value > result.logits[0] {
            result.ids[1] = result.ids[0];
            result.logits[1] = result.logits[0];
            result.ids[0] = i as u32;
            result.logits[0] = value;
        } else if value > result.logits[1] {
            result.ids[1] = i as u32;
            result.logits[1] = value;
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Greedy selection handles negative logits and chooses the first tie
    /// (upstream's argmax test).
    #[test]
    fn the_argmax_pins() {
        assert_eq!(1, argmax(&[0xc000, 0x3f80, 0x3f80, 0xbf80]).unwrap());
        assert_eq!(0, argmax(&[0xbf80, 0xc000]).unwrap());
        assert_eq!(Err(Error::NonfiniteLogits), argmax(&[0x7fc0]));
        assert_eq!(Err(Error::BadLogits), argmax(&[]));
    }

    #[test]
    fn the_argmax_le_bytes_match_the_word_view() {
        let values = [0xc000u16, 0x3f80, 0x3f80, 0xbf80];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(argmax(&values), argmax_le_bytes(&bytes, values.len()));
        let nonfinite = [0x7fc0u16];
        let bytes: Vec<u8> = nonfinite.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(Err(Error::NonfiniteLogits), argmax_le_bytes(&bytes, 1));
        assert_eq!(Err(Error::BadLogits), argmax_le_bytes(&[], 0));
    }

    /// Top-two margins retain first-ID ties and reject nonfinite scores
    /// (upstream's topTwo test).
    #[test]
    fn the_top_two_pins() {
        let top = top_two(&[0x3f80, 0x4000, 0x4000, 0xbf80]).unwrap();
        assert_eq!(&[1u32, 2], &top.ids);
        assert_eq!(&[2.0f32, 2.0], &top.logits);
        assert_eq!(Err(Error::NonfiniteLogits), top_two(&[0x3f80, 0x7fc0]));
    }
}

/// The session's runner error (upstream session.zig's error set over the
/// runner's).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionError {
    BadPrompt,
    RoundNotReady,
    BadPlan,
    BadGpu,
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            SessionError::BadPrompt => "the prompt does not fit the runner",
            SessionError::RoundNotReady => "the runner is not ready for this round",
            SessionError::BadPlan => "the round's plan refused",
            SessionError::BadGpu => "the round's GPU walk refused",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for SessionError {}

/// One greedy stream without drafts over rendered ids (upstream
/// session.zig:7  Session). macOS-gated: the runner owns a Metal device.
#[cfg(target_os = "macos")]
use crate::decode_round::Runner;

#[cfg(target_os = "macos")]
pub struct Session<'a> {
    pub runner: &'a mut crate::decode_round::Runner,
    pub reference_tree: bool,
}

#[cfg(target_os = "macos")]
impl<'a> Session<'a> {
    /// Prompt chunks of up to `chunk` rows (upstream session.zig:10
    /// prefill).
    pub fn prefill(
        &mut self,
        ids: &[u32],
        chunk: usize,
    ) -> Result<(), SessionError> {
        let capacity = self.runner_frame_capacity();
        let offset0 = self.runner_offset(0) as usize;
        if ids.is_empty()
            || chunk == 0
            || chunk > capacity
            || ids.len() > capacity - offset0
        {
            return Err(SessionError::BadPrompt);
        }
        self.set_prompt(true);
        let result = (|| {
            let mut first = 0usize;
            while first < ids.len() {
                let end = (ids.len()).min(first + chunk);
                self.feed(
                    &ids[first..end],
                    if end == ids.len() {
                        crate::forward::Head::Last
                    } else {
                        crate::forward::Head::None
                    },
                )?;
                first = end;
            }
            Ok(())
        })();
        self.set_prompt(false);
        result
    }

    /// One prompt chunk (upstream session.zig:19  promptChunk).
    pub fn prompt_chunk(&mut self, ids: &[u32], last: bool) -> Result<(), SessionError> {
        let capacity = self.runner_frame_capacity();
        if ids.is_empty() || ids.len() > capacity {
            return Err(SessionError::BadPrompt);
        }
        self.set_prompt(true);
        let result = self.feed(
            ids,
            if last { crate::forward::Head::Last } else { crate::forward::Head::None },
        );
        self.set_prompt(false);
        result
    }

    /// Prompt rows with decoded rows' arithmetic (upstream session.zig:25
    /// decodeChunk).
    pub fn decode_chunk(&mut self, ids: &[u32], last: bool) -> Result<(), SessionError> {
        let capacity = self.runner_frame_capacity();
        if ids.is_empty() || ids.len() > capacity {
            return Err(SessionError::BadPrompt);
        }
        self.feed(
            ids,
            if last { crate::forward::Head::Last } else { crate::forward::Head::None },
        )
    }

    /// One decoded token (upstream session.zig:30  step).
    pub fn step(&mut self, token: u32) -> Result<(), SessionError> {
        self.feed(&[token], crate::forward::Head::Last)
    }

    /// The greedy head (upstream session.zig:33  greedy).
    pub fn greedy(&self) -> Result<u32, SessionError> {
        let (failed, active, offset0) = self.runner_state();
        if failed || active || offset0 == 0 {
            return Err(SessionError::RoundNotReady);
        }
        let (vocab, buffer) = self.runner_logits();
        argmax_le_bytes(buffer.bytes(), vocab).map_err(|_| SessionError::BadPlan)
    }

    /// Hash committed recurrent bytes, visible KV prefixes and the last
    /// row's logits (upstream session.zig:40  fingerprint).
    pub fn fingerprint(&self) -> Result<[u8; 32], SessionError> {
        use sha2::{Digest, Sha256};
        let (failed, active, offset0, slots) = self.runner_state4();
        if active || failed || offset0 == 0 {
            return Err(SessionError::RoundNotReady);
        }
        let mut hash = Sha256::new();
        hash.update(offset0.to_ne_bytes());
        let layers = self.runner_gdn_layers();
        for layer in 0..layers {
            hash.update(
                self.runner_committed(layer, 0, true)
                    .map_err(|_| SessionError::BadPlan)?,
            );
            hash.update(
                self.runner_committed(layer, 0, false)
                    .map_err(|_| SessionError::BadPlan)?,
            );
        }
        let kv_heads = self.runner_kv_heads();
        let cache_layers = self.runner_cache_layers(slots);
        for layer in 0..cache_layers {
            let (keys, keys_off, values, values_off, capacity, key_stride, value_stride) =
                self.runner_cache(layer * slots);
            for (ref_, offset, stride) in [
                (keys, keys_off, key_stride),
                (values, values_off, value_stride),
            ] {
                let head_stride = if stride == 0 {
                    capacity as usize * 256
                } else {
                    stride as usize
                };
                for head in 0..kv_heads {
                    hash.update(self.runner_cache_bytes(
                        ref_,
                        offset + head * head_stride * 2,
                        offset0 as usize * 256 * 2,
                    ));
                }
            }
        }
        hash.update(self.runner_logits_bytes());
        Ok(hash.finalize().into())
    }

    fn feed(&mut self, ids: &[u32], head: crate::forward::Head) -> Result<(), SessionError> {
        let round = crate::round_plan::Round::init(
            &[crate::round_plan::Input {
                slot: 0,
                start: self.runner_offset(0),
                capacity: self.runner_capacity(),
                ids,
                parents: None,
            }],
            self.runner_conv_kernel() as u32,
            self.runner_slots(),
            self.runner_vocab(),
        )
        .map_err(|_| SessionError::BadPlan)?;
        if !self.reference_tree {
            return self
                .runner
                .advance(&round, head)
                .map_err(|_| SessionError::BadGpu);
        }
        self.runner
            .verify_head(&round, head)
            .map_err(|_| SessionError::BadGpu)?;
        let path: Vec<u32> = (0..ids.len() as u32).collect();
        let paths: Vec<&[u32]> = vec![&path];
        self.runner
            .keep(&round, &paths)
            .map_err(|_| SessionError::BadGpu)
    }

    // the runner's fields ride the port's raw-pointer bridge (the session
    // holds &mut Runner; the runner owns the model)
    fn runner_frame_capacity(&self) -> usize {
        (*self.runner).frame_capacity() as usize
    }

    fn runner_offset(&self, slot: usize) -> u32 {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).offset(slot) }
    }

    fn runner_capacity(&self) -> u32 {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).capacity() }
    }

    fn runner_slots(&self) -> u32 {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).slots() }
    }

    fn runner_vocab(&self) -> u32 {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).vocab() }
    }

    fn runner_conv_kernel(&self) -> usize {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).conv_kernel() }
    }

    fn set_prompt(&mut self, prompt: bool) {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).set_prompt(prompt) }
    }

    fn runner_state(&self) -> (bool, bool, u32) {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).state() }
    }

    fn runner_state4(&self) -> (bool, bool, u32, usize) {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).state4() }
    }

    fn runner_gdn_layers(&self) -> usize {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).gdn_layers() }
    }

    fn runner_committed(
        &self,
        layer: usize,
        slot: usize,
        recurrent: bool,
    ) -> Result<&'a [u8], crate::gdn_pool_gpu::Error> {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).committed(layer, slot, recurrent) }
    }

    fn runner_kv_heads(&self) -> usize {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).kv_heads() }
    }

    fn runner_cache_layers(&self, slots: usize) -> usize {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).cache_layers(slots) }
    }

    fn runner_cache(
        &self,
        index: usize,
    ) -> (
        &'a tensorfold_metal::Buffer,
        usize,
        &'a tensorfold_metal::Buffer,
        usize,
        u32,
        u32,
        u32,
    ) {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).cache_ref(index) }
    }

    fn runner_cache_bytes(
        &self,
        buffer: &'a tensorfold_metal::Buffer,
        offset: usize,
        len: usize,
    ) -> &'a [u8] {
        &buffer.bytes()[offset..][..len]
    }

    fn runner_logits(&self) -> (usize, &'a tensorfold_metal::Buffer) {
        unsafe { let ptr: *mut Runner = std::ptr::from_ref(&*self.runner).cast_mut(); (*ptr).logits() }
    }

    fn runner_logits_bytes(&self) -> &'a [u8] {
        let (vocab, buffer) = self.runner_logits();
        &buffer.bytes()[..vocab * 2]
    }
}
