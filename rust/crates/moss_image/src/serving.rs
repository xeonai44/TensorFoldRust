//! The host-visible parts of MOSS-Image's serving: request limits and
//! validation, the two-slot queue, the chat-template splice and the
//! failure-isolation policy.
//!
//! Port of `zig/src/native/moss_image_host.zig` (514 lines) and
//! `zig/src/native/moss_image_spec.zig`. The CUDA encoder/transformer/decoder
//! and worker thread stay with the recorded device walks; recognition and
//! option refusals already live in `tensorfold_core::pipeline_registry`.

use crate::config::PIXELS_PER_ROW;
use crate::encoder_config::MAX_ROWS;

/// Upstream: `moss_image_spec.zig` limits.
pub const MAX_SIDE: u16 = 1536;
pub const MAX_PIXELS: u32 = 1_572_864;
pub const MAX_STEPS: u32 = 200;
/// The prompt encoder's 4,096 rows less the chat template's own tokens around a prompt.
pub const MAX_PROMPT_TOKENS: u32 = 4096 - 32;

/// The limits the host publishes in its `Info.image`.
///
/// Upstream: `moss_image_spec.zig  pub fn limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_side: u16,
    pub max_pixels: u32,
    pub max_steps: u32,
    pub max_prompt_tokens: u32,
}

pub fn limits() -> Limits {
    Limits {
        max_side: MAX_SIDE,
        max_pixels: MAX_PIXELS,
        max_steps: MAX_STEPS,
        max_prompt_tokens: MAX_PROMPT_TOKENS,
    }
}

/// The host's arrivals: `depth` requests held at once, one picture running,
/// served first come first served.
///
/// Upstream: `moss_image_host.zig:16  pub const Queue`.
/// One picture runs and one waits; a third request is refused with 503 until
/// a slot frees.
pub const QUEUE_DEPTH: usize = 2;

#[derive(Clone, Debug)]
pub struct Queue {
    slots: [Option<u64>; QUEUE_DEPTH],
    /// The waiting slots in arrival order, the oldest at `head`.
    order: [u8; QUEUE_DEPTH],
    head: usize,
    len: usize,
}

impl Default for Queue {
    fn default() -> Self {
        Queue {
            slots: [None; QUEUE_DEPTH],
            order: [0; QUEUE_DEPTH],
            head: 0,
            len: 0,
        }
    }
}

impl Queue {
    pub const DEPTH: usize = QUEUE_DEPTH;

    pub fn new() -> Queue {
        Queue::default()
    }

    /// The slot `id` takes, or None when `depth` requests are already held.
    ///
    /// Upstream: `moss_image_host.zig:30  pub fn admit`.
    pub fn admit(&mut self, id: u64) -> Option<usize> {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some(id);
                self.order[(self.head + self.len) % QUEUE_DEPTH] = i as u8;
                self.len += 1;
                return Some(i);
            }
        }
        None
    }

    /// The oldest waiting slot: its picture begins, and the slot stays held
    /// until it finishes.
    ///
    /// Upstream: `moss_image_host.zig:41  pub fn next`.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<usize> {
        if self.len == 0 {
            return None;
        }
        let slot = self.order[self.head] as usize;
        self.head = (self.head + 1) % QUEUE_DEPTH;
        self.len -= 1;
        Some(slot)
    }

    /// The slot `id` holds, waiting or running.
    ///
    /// Upstream: `moss_image_host.zig:51  pub fn find`.
    pub fn find(&self, id: u64) -> Option<usize> {
        self.slots
            .iter()
            .position(|slot| *slot == Some(id))
    }

    /// The slot's request is over: the next arrival may take it.
    ///
    /// Upstream: `moss_image_host.zig:58  pub fn release`.
    pub fn release(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            *s = None;
        }
    }

    /// How many requests the host holds now.
    ///
    /// Upstream: `moss_image_host.zig:65  pub fn held`.
    pub fn held(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }
}

/// A picture request's fields the validation reads.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImageRequest {
    pub width: usize,
    pub height: usize,
    pub steps: u32,
    pub guidance: f64,
    pub prompt_len: usize,
    pub negative_len: usize,
    /// The caller's PNG list; empty until the host appends its one PNG.
    pub png_len: usize,
}

/// Every limit checked before a slot is taken, so a refused request holds
/// nothing.
///
/// Upstream: `moss_image_host.zig:151  fn valid`.
pub fn valid_request(cap: Limits, r: &ImageRequest) -> bool {
    if r.width == 0 || r.height == 0 {
        return false;
    }
    if r.width % PIXELS_PER_ROW != 0 || r.height % PIXELS_PER_ROW != 0 {
        return false;
    }
    if r.width > cap.max_side as usize || r.height > cap.max_side as usize {
        return false;
    }
    if (r.width as u64) * (r.height as u64) > cap.max_pixels as u64 {
        return false;
    }
    if r.steps < 1 || r.steps > cap.max_steps {
        return false;
    }
    if !r.guidance.is_finite() || r.guidance < 1.0 {
        return false;
    }
    if r.prompt_len == 0 || r.prompt_len > cap.max_prompt_tokens as usize {
        return false;
    }
    if r.negative_len > cap.max_prompt_tokens as usize {
        return false;
    }
    r.png_len == 0
}

/// The publisher's chat template around a request's ids, cut at the encoder's
/// longest prompt as the pipeline cuts it.
///
/// Upstream: `moss_image_host.zig:445  pub fn bracket`.
pub fn bracket(before: &[u32], ids: &[u32], after: &[u32]) -> Vec<u32> {
    let total = (before.len() + ids.len() + after.len()).min(MAX_ROWS);
    let mut out = Vec::with_capacity(total);
    for part in [before, ids, after] {
        let take = part.len().min(total - out.len());
        out.extend_from_slice(&part[..take]);
        if out.len() == total {
            break;
        }
    }
    out
}

/// A picture's finish reason (upstream `api.Reason`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Stop,
    Cancelled,
    Failed,
}

/// What a stage error did to the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailClass {
    /// Out of device/host memory fails this picture alone; the engine keeps serving.
    FailedAlone,
    /// Any other error takes the engine out of service.
    Broken,
}

/// The host's queue and failure state without a device or worker thread.
///
/// Upstream: the `Queue`/`broken`/`finish`/`fail` pieces of `Host`.
#[derive(Clone, Debug, Default)]
pub struct HostState {
    pub queue: Queue,
    pub broken: bool,
    pub finished_events: usize,
    pub last_reason: Option<Reason>,
    pub last_message: String,
}

impl HostState {
    pub fn new() -> HostState {
        HostState::default()
    }

    /// Whether a new picture may be admitted (`not closing and not broken`).
    ///
    /// Upstream: `moss_image_host.zig:169  submitImage`'s gate.
    #[must_use]
    pub fn admits(&self) -> bool {
        !self.broken
    }

    /// A stage's error: a LoRA refusal fails this picture alone with its
    /// reason; an out-of-memory fails this picture alone; any other takes the
    /// engine out of service.
    ///
    /// Upstream: `moss_image_host.zig:380  pub fn fail`.
    pub fn fail(&mut self, slot: usize, err: &str) -> FailClass {
        let message = if let Some(why) = lora_why(err) {
            why.to_string()
        } else {
            err.to_string()
        };
        let alone = lora_why(err).is_some()
            || err == "OutOfMemory"
            || err == "OutOfDeviceMemory";
        self.queue.release(slot);
        self.finished_events += 1;
        self.last_reason = Some(Reason::Failed);
        self.last_message = message;
        if alone {
            FailClass::FailedAlone
        } else {
            self.broken = true;
            FailClass::Broken
        }
    }
}

/// A requested LoRA the folder lacks or that fails a check: that request
/// fails alone, the engine keeps serving.
///
/// Upstream: `moss_image_host.zig:424  fn loraWhy`.
#[must_use]
pub fn lora_why(err: &str) -> Option<&'static str> {
    Some(match err {
        "LoraNotFound" => "a requested LoRA is not in the server's LoRA folder (the server log names the path)",
        "LoraModules" | "MismatchedTensorShape" | "UntargetedModule" | "TargetModuleNotAllowed"
        | "MissingTargetFactors" => {
            "a requested LoRA does not fit this model's transformer (the server log names the module)"
        }
        "UnsupportedLoRAVariant" | "UnsupportedAdapterType" | "UnsupportedTargetModules"
        | "UnsupportedAdapterDType" => {
            "a requested LoRA is a kind this engine does not read (the server log says which)"
        }
        "BadLoraName" | "BadLoraScale" => "a requested LoRA's name or scale is not valid",
        "LoraCacheFull" => {
            "the requested LoRAs together need more device memory than TF_LORA_CACHE_MIB allows (the server log says how much)"
        }
        "LoraScaleOverflow" => {
            "a requested LoRA's scale (alpha / rank, times the requested strength) is too large for fp32"
        }
        "InexactAdapterFactor" => {
            "a requested LoRA has a value the GPU can't hold exactly (the server log names the module)"
        }
        "LoraUnreadable" | "LoraKeys" | "LoraMissingFactor" | "BadAlpha" | "DuplicateFactor"
        | "EmptyAdapter" | "InvalidAdapterConfig" | "InvalidAlpha" | "InvalidRank"
        | "InvalidTargetModules" | "MalformedAdapterName" | "MissingFactor" | "NonFiniteAdapter" => {
            "a requested LoRA file cannot be read as a LoRA (the server log says why)"
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `moss_image_host_test.zig:43  test "MOSS-Image: the limits a picture request is held to are the API's own, unloosened"`.
    #[test]
    fn moss_image_the_limits_a_picture_request_is_held_to_are_the_apis_own_unloosened() {
        let l = limits();
        assert_eq!(1536, l.max_side);
        assert_eq!(1_572_864, l.max_pixels);
        assert_eq!(200, l.max_steps);
        assert!(l.max_prompt_tokens > 0 && l.max_prompt_tokens < 4096);
        assert_eq!(l.max_pixels, 1536 * 1024);
    }

    /// Upstream: `moss_image_host_test.zig:83  test "MOSS-Image: the chat template's ids bracket a prompt, cut at the encoder's longest"`.
    #[test]
    fn moss_image_the_chat_templates_ids_bracket_a_prompt_cut_at_the_encoders_longest() {
        let before = [1u32, 2, 3];
        let after = [8u32, 9];
        let ids = bracket(&before, &[5, 6], &after);
        assert_eq!(vec![1, 2, 3, 5, 6, 8, 9], ids);
        let none = bracket(&before, &[], &after);
        assert_eq!(vec![1, 2, 3, 8, 9], none);
        let long: Vec<u32> = (0..4096).map(|i| (i % 7) as u32).collect();
        let cut = bracket(&before, &long, &after);
        assert_eq!(4096, cut.len());
        assert_eq!(&before, &cut[..before.len()]);
    }

    /// Upstream: `moss_image_host_test.zig:104  test "MOSS-Image: the queue holds one picture and one arrival, serves them in order and frees a slot"`.
    #[test]
    fn moss_image_the_queue_holds_one_picture_and_one_arrival_serves_them_in_order_and_frees_a_slot() {
        let mut q = Queue::new();
        assert_eq!(2, Queue::DEPTH);
        let first = q.admit(11).expect("admitted");
        let second = q.admit(12).expect("admitted");
        assert_eq!(2, q.held());
        assert_eq!(None, q.admit(13)); // the third request is the 503 the route answers
        assert_eq!(Some(first), q.next());
        assert_eq!(Some(second), q.next());
        assert_eq!(None, q.next());
        assert_eq!(2, q.held());
        assert_eq!(Some(first), q.find(11));
        assert_eq!(Some(second), q.find(12));
        assert_eq!(None, q.find(13));
        q.release(first);
        assert_eq!(1, q.held());
        let third = q.admit(13).expect("admitted");
        assert_eq!(first, third);
        assert_eq!(Some(third), q.next());
    }

    /// Upstream: `moss_image_host_test.zig:133  test "MOSS-Image: a device OOM fails its picture alone, and the engine still serves"`.
    #[test]
    fn moss_image_a_device_oom_fails_its_picture_alone_and_the_engine_still_serves() {
        let mut h = HostState::new();
        let slot = h.queue.admit(1).expect("admitted");
        assert_eq!(FailClass::FailedAlone, h.fail(slot, "OutOfDeviceMemory"));
        assert_eq!(Some(Reason::Failed), h.last_reason);
        assert_eq!(1, h.finished_events);
        assert!(!h.broken);
        assert_eq!(0, h.queue.held());
        // the engine still serves: the freed slot takes the next picture
        let next = h.queue.admit(2).expect("admitted");
        assert_eq!(slot, next);
    }

    /// Port-added: request validation rejects every bound the upstream `valid` checked.
    #[test]
    fn port_added_valid_request_checks_geometry_steps_guidance_prompt_and_png_slot() {
        let cap = limits();
        let good = ImageRequest {
            width: 16,
            height: 16,
            steps: 1,
            guidance: 1.0,
            prompt_len: 1,
            negative_len: 0,
            png_len: 0,
        };
        assert!(valid_request(cap, &good));
        for bad in [
            ImageRequest { width: 0, ..good },
            ImageRequest { width: 17, ..good },
            ImageRequest { width: 1552, ..good },
            ImageRequest { steps: 0, ..good },
            ImageRequest { steps: 201, ..good },
            ImageRequest { guidance: f64::NAN, ..good },
            ImageRequest { guidance: 0.5, ..good },
            ImageRequest { prompt_len: 0, ..good },
            ImageRequest { negative_len: 5000, ..good },
            ImageRequest { png_len: 1, ..good },
        ] {
            assert!(!valid_request(cap, &bad));
        }
    }

    /// Mirrors `moss_out_of_service_check.zig`: each LoRA refusal kind fails its
    /// request alone with an event naming the LoRA, and the engine keeps serving.
    #[test]
    fn moss_lora_refusals_fail_one_request_with_a_named_reason_and_keep_serving() {
        let refusals: &[&str] = &[
            "LoraNotFound", "LoraCacheFull", "LoraUnreadable", "LoraKeys", "LoraMissingFactor",
            "LoraModules", "LoraScaleOverflow", "BadAlpha", "BadLoraName", "BadLoraScale",
            "DuplicateFactor", "EmptyAdapter", "InexactAdapterFactor", "InvalidAdapterConfig",
            "InvalidAlpha", "InvalidRank", "InvalidTargetModules", "MalformedAdapterName",
            "MismatchedTensorShape", "MissingFactor", "MissingTargetFactors", "NonFiniteAdapter",
            "TargetModuleNotAllowed", "UnsupportedAdapterDType", "UnsupportedAdapterType",
            "UnsupportedLoRAVariant", "UnsupportedTargetModules", "UntargetedModule",
        ];
        let mut h = HostState::new();
        for (i, name) in refusals.iter().enumerate() {
            assert!(lora_why(name).is_some(), "{name}");
            let slot = h.queue.admit(i as u64 + 2).expect("admitted");
            assert_eq!(h.fail(slot, name), FailClass::FailedAlone, "{name}");
            assert_eq!(Some(Reason::Failed), h.last_reason);
            assert!(h.last_message.contains("LoRA"), "{name}: {}", h.last_message);
            assert!(!h.broken, "{name}");
            assert_eq!(0, h.queue.held());
        }
    }

    /// Mirrors `moss_out_of_service_check.zig` "moss out of service": a non-OOM
    /// failure marks the engine broken with one failed event; every later
    /// submit closes.
    #[test]
    fn moss_out_of_service_a_non_oom_failure_breaks_the_engine_and_later_requests_close() {
        let mut h = HostState::new();
        let slot = h.queue.admit(1).expect("admitted");
        assert_eq!(h.fail(slot, "LatentRows"), FailClass::Broken);
        assert!(h.broken);
        assert_eq!(Some(Reason::Failed), h.last_reason);
        assert_eq!("LatentRows", h.last_message);
        assert_eq!(1, h.finished_events);
        assert_eq!(0, h.queue.held());
        // upstream submitImage checks `h.closing or h.broken` before admitting
        assert!(!h.admits());
        // host OutOfMemory also fails alone
        let mut h = HostState::new();
        let slot = h.queue.admit(1).expect("admitted");
        assert_eq!(h.fail(slot, "OutOfMemory"), FailClass::FailedAlone);
        assert!(!h.broken);
    }
}
