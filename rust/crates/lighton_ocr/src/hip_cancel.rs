//! Host slice of LightOnOCR's HIP vision feature reservation cancellation:
//! `zig/src/families/lighton_ocr/backend/hip/vision.zig` (`For(Tower).encodeCancelable`
//! `:75`-`:90` and its tower-drain test `:108`).
//!
//! The device tower and HIP launches stay unported; this module keeps the safe
//! host control flow and the cancellation polling/drain order over the lanes
//! `serve_cancel` helpers.

use crate::config::Config;
use crate::hip_native::Limits;
use crate::hip_vision::{Image, Span, VisionError, validate};
use tensorfold_lanes::serve_cancel::{CancelError, poll};
use tensorfold_lanes::stream::CancelCheck;

/// Reborrow an optional hook with the current call's lifetime (upstream
/// copies its ctx+fn `?CancelCheck`).
fn reborrow<'a>(hook: &'a mut Option<&mut dyn CancelCheck>) -> Option<&'a mut dyn CancelCheck> {
    hook.as_mut().map(|h| &mut **h as &mut dyn CancelCheck)
}

/// Refusals of the host image encode (`vision.zig:108`'s `anyerror`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EncodeError {
    Vision(VisionError),
    BadImageSpan,
    Cancelled,
    Sync(String),
    Tower(String),
}

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EncodeError::Vision(e) => write!(f, "{e}"),
            EncodeError::BadImageSpan => f.write_str("BadImageSpan"),
            EncodeError::Cancelled => f.write_str("Cancelled"),
            EncodeError::Sync(e) => f.write_str(e),
            EncodeError::Tower(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for EncodeError {}

impl From<CancelError> for EncodeError {
    fn from(e: CancelError) -> EncodeError {
        match e {
            CancelError::Cancelled => EncodeError::Cancelled,
            CancelError::Stream(s) => EncodeError::Sync(s),
        }
    }
}

/// Safe host `Tower.encodeCancelable` seam (`vision.zig:128` mock tower).
/// The mock and a future HIP tower both receive the cancellation hook and the
/// destination offset in the shared flattened feature buffer.
pub trait TowerEncode {
    /// # Errors
    /// The tower's cancellation/synchronization or device refusal.
    fn encode_cancelable(
        &mut self,
        pixels: &[u8],
        gh: u32,
        gw: u32,
        out: u64,
        cancel: Option<&mut dyn CancelCheck>,
    ) -> Result<(), EncodeError>;
}

/// Host `For(Tower)` view (`vision.zig:62`): one configuration, its image
/// limits and the tower receiving each image's pixels and destination offset.
pub struct VisionHost<'a, T> {
    pub config: &'a Config,
    pub limits: Limits,
    pub tower: &'a mut T,
}

impl<T: TowerEncode> VisionHost<'_, T> {
    /// Write each image into the persistent feature reservation after polling
    /// cancellation, validating every interval and checking the span count
    /// (`vision.zig:75`-`:90` `For(Tower).encodeCancelable`).
    ///
    /// # Errors
    /// [`EncodeError::Cancelled`] / [`EncodeError::Sync`] from cancellation,
    /// [`EncodeError::Vision`] from [`validate`], [`EncodeError::BadImageSpan`]
    /// when `spans.len() != images.len()`, or the tower's own error.
    pub fn encode_cancelable(
        &mut self,
        images: &[Image<'_>],
        prompt_len: usize,
        out: u64,
        spans: &mut [Span],
        mut cancel: Option<&mut dyn CancelCheck>,
    ) -> Result<(), EncodeError> {
        poll(reborrow(&mut cancel))?;
        let _ =
            validate(self.config, self.limits, images, prompt_len).map_err(EncodeError::Vision)?;
        if spans.len() != images.len() {
            return Err(EncodeError::BadImageSpan);
        }
        let mut at: u64 = 0;
        for (im, span) in images.iter().zip(spans.iter_mut()) {
            poll(reborrow(&mut cancel))?;
            let dst = out + at * u64::from(self.config.hidden) * 2;
            self.tower
                .encode_cancelable(im.pixels, im.gh, im.gw, dst, reborrow(&mut cancel))?;
            *span = Span {
                at: im.at,
                tokens: im.tokens,
                features: dst,
            };
            at += u64::from(im.tokens);
        }
        poll(reborrow(&mut cancel))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SAMPLE;
    use crate::hip_native::ImageShare;
    use std::cell::RefCell;
    use std::rc::Rc;
    use tensorfold_lanes::serve_cancel::{SyncStream, drain};

    struct MockState {
        queued: bool,
        completed_layers: usize,
        started_images: usize,
        finished_images: usize,
        stop_after: Option<usize>,
        polled_before_drain: bool,
    }

    impl Default for MockState {
        fn default() -> MockState {
            MockState {
                queued: false,
                completed_layers: 0,
                started_images: 0,
                finished_images: 0,
                stop_after: Some(3),
                polled_before_drain: false,
            }
        }
    }

    struct MockTower(Rc<RefCell<MockState>>);

    struct MockHook(Rc<RefCell<MockState>>);

    impl SyncStream for MockTower {
        fn synchronize(&mut self) -> Result<(), CancelError> {
            let mut m = self.0.borrow_mut();
            if m.queued {
                m.completed_layers += 1;
            }
            m.queued = false;
            Ok(())
        }
    }

    impl CancelCheck for MockHook {
        fn is_cancelled(&mut self) -> bool {
            let mut m = self.0.borrow_mut();
            m.polled_before_drain = m.polled_before_drain || m.queued;
            m.stop_after.is_some_and(|at| m.completed_layers >= at)
        }
    }

    impl TowerEncode for MockTower {
        fn encode_cancelable(
            &mut self,
            _pixels: &[u8],
            _gh: u32,
            _gw: u32,
            _out: u64,
            mut cancel: Option<&mut dyn CancelCheck>,
        ) -> Result<(), EncodeError> {
            poll(reborrow(&mut cancel))?;
            self.0.borrow_mut().started_images += 1;
            let result = self.drain_layers(&mut cancel);
            if result.is_err() {
                let _ = SyncStream::synchronize(self);
            }
            result
        }
    }

    impl MockTower {
        fn drain_layers(
            &mut self,
            cancel: &mut Option<&mut dyn CancelCheck>,
        ) -> Result<(), EncodeError> {
            for _ in 0..24 {
                drain(self, reborrow(cancel))?;
                self.0.borrow_mut().queued = true;
            }
            drain(self, reborrow(cancel))?;
            self.0.borrow_mut().finished_images += 1;
            Ok(())
        }
    }

    fn sample() -> Config {
        Config::parse(SAMPLE.as_bytes()).unwrap()
    }

    /// Mirrors `vision.zig:108` test "LightOnOCR HIP image cancellation stops
    /// mid-layer sequence and the next request can reuse the reservation".
    #[test]
    fn image_cancellation_stops_mid_layer_and_next_request_reuses_reservation() {
        let c = sample();
        let state = Rc::new(RefCell::new(MockState::default()));
        let mut tower = MockTower(state.clone());
        let mut hook = MockHook(state.clone());
        let pixels = [0u8; 4 * 588];
        let images = [
            Image {
                pixels: &pixels,
                gh: 2,
                gw: 2,
                at: 0,
                tokens: 1,
            },
            Image {
                pixels: &pixels,
                gh: 2,
                gw: 2,
                at: 1,
                tokens: 1,
            },
        ];
        let mut spans = [Span {
            at: 0,
            tokens: 0,
            features: 0,
        }; 2];
        let limits = Limits {
            image_tokens: 2,
            max_images: 2,
            image_share: ImageShare::Request,
        };
        assert_eq!(
            Err(EncodeError::Cancelled),
            VisionHost {
                config: &c,
                limits,
                tower: &mut tower,
            }
            .encode_cancelable(&images, 2, 0x10000, &mut spans, Some(&mut hook))
        );
        {
            let m = state.borrow();
            assert_eq!(3, m.completed_layers);
            assert_eq!(1, m.started_images);
            assert_eq!(0, m.finished_images);
            assert!(!m.queued && !m.polled_before_drain);
        }
        assert_eq!(0, spans[0].tokens);

        state.borrow_mut().stop_after = None;
        VisionHost {
            config: &c,
            limits,
            tower: &mut tower,
        }
        .encode_cancelable(&images, 2, 0x10000, &mut spans, Some(&mut hook))
        .unwrap();
        {
            let m = state.borrow();
            assert_eq!(51, m.completed_layers);
            assert_eq!(2, m.finished_images);
            assert!(!m.queued && !m.polled_before_drain);
        }
        assert_eq!(
            Span {
                at: 0,
                tokens: 1,
                features: 0x10000
            },
            spans[0]
        );
        assert_eq!(
            Span {
                at: 1,
                tokens: 1,
                features: 0x10000 + 2048
            },
            spans[1]
        );

        state.borrow_mut().stop_after = Some(0);
        assert_eq!(
            Err(EncodeError::Cancelled),
            VisionHost {
                config: &c,
                limits,
                tower: &mut tower,
            }
            .encode_cancelable(&images, 2, 0x10000, &mut spans, Some(&mut hook))
        );
        assert_eq!(3, state.borrow().started_images);
    }

    /// Port-added: cancellation is polled before validation, a span-count
    /// mismatch refuses with `BadImageSpan`, validation refusals map through,
    /// and a missing hook leaves the tower asynchronous.
    #[test]
    fn cancellation_precedes_validation_and_null_hook_stays_asynchronous() {
        let c = sample();
        let state = Rc::new(RefCell::new(MockState {
            stop_after: Some(0),
            ..MockState::default()
        }));
        let mut tower = MockTower(state.clone());
        let mut hook = MockHook(state.clone());
        let pixels = [0u8; 4 * 588];
        let images = [Image {
            pixels: &pixels,
            gh: 2,
            gw: 2,
            at: 0,
            tokens: 1,
        }];
        let mut spans = [Span {
            at: 0,
            tokens: 0,
            features: 0,
        }; 2];
        let limits = Limits {
            image_tokens: 2,
            max_images: 2,
            image_share: ImageShare::Request,
        };
        // cancelled wins over the span-count mismatch and validation
        assert_eq!(
            Err(EncodeError::Cancelled),
            VisionHost {
                config: &c,
                limits,
                tower: &mut tower,
            }
            .encode_cancelable(&images, 2, 0x10000, &mut spans, Some(&mut hook))
        );
        assert_eq!(0, state.borrow().started_images);

        let mut spans2 = [Span {
            at: 0,
            tokens: 0,
            features: 0,
        }];
        assert_eq!(
            Err(EncodeError::BadImageSpan),
            VisionHost {
                config: &c,
                limits,
                tower: &mut tower,
            }
            .encode_cancelable(&images, 2, 0x10000, &mut spans, None)
        );
        let bad = [Image { gh: 1, ..images[0] }];
        assert_eq!(
            Err(EncodeError::Vision(VisionError::BadImagePatches)),
            VisionHost {
                config: &c,
                limits,
                tower: &mut tower,
            }
            .encode_cancelable(&bad, 2, 0x10000, &mut spans2, None)
        );
        state.borrow_mut().stop_after = None;
        VisionHost {
            config: &c,
            limits,
            tower: &mut tower,
        }
        .encode_cancelable(&images, 2, 0x10000, &mut spans2, None)
        .unwrap();
        let m = state.borrow();
        assert!(!m.polled_before_drain);
        assert_eq!(1, m.finished_images);
    }
}
