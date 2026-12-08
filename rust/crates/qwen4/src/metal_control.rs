//! Fault controls share one typed constant buffer, outside every
//! production binding through slot 17.
//!
//! Port of `zig/src/families/qwen4/metal_control.zig` (61 lines): the
//! control struct's declaration, the encoder's byte binding, the binding
//! audit, and the source pack that renames the production argument.

use tensorfold_flashnext::geometry_source;

/// The control's buffer slot (upstream metal_control.zig:4 slot).
pub const SLOT: usize = 17;

/// The control's fields (upstream metal_control.zig:5 Params).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Params {
    pub repeat: u32,
}

/// The Metal declaration the pack prepends (upstream metal_control.zig:6).
pub const DECLARATION: &str = "struct Qwen4Control { uint repeat; };\n";

/// The control refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlError {
    Qwen4MetalBinding,
    Qwen4ControlBindingCollision,
    Qwen4ControlArgumentMissing,
    Qwen4ControlSourceChanged,
}

impl std::fmt::Display for ControlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ControlError::Qwen4MetalBinding => "Qwen4MetalBinding",
            ControlError::Qwen4ControlBindingCollision => "Qwen4ControlBindingCollision",
            ControlError::Qwen4ControlArgumentMissing => "Qwen4ControlArgumentMissing",
            ControlError::Qwen4ControlSourceChanged => "Qwen4ControlSourceChanged",
        })
    }
}

impl std::error::Error for ControlError {}

impl From<geometry_source::HybridGeometrySourceChanged> for ControlError {
    fn from(_: geometry_source::HybridGeometrySourceChanged) -> Self {
        ControlError::Qwen4ControlSourceChanged
    }
}

/// The encoder's byte binding the control needs (upstream's `anytype`
/// encoder with its `setBytes`).
pub trait SetBytes {
    fn set_bytes(&self, bytes: &[u8], index: usize);
}

/// Bind the repeat into the control's slot (upstream metal_control.zig:7
/// bind).
pub fn bind<E: SetBytes>(encoder: &E, repeat: u32) {
    let params = Params { repeat };
    encoder.set_bytes(&params.repeat.to_ne_bytes(), SLOT);
}

/// Every `[[buffer(N)]]` must name a slot the Metal table allows
/// (upstream metal_control.zig:11 audit).
pub fn audit(source: &str) -> Result<(), ControlError> {
    let marker = "[[buffer(";
    let mut cursor: usize = 0;
    while let Some(rel) = source[cursor..].find(marker) {
        let start = cursor + rel;
        let end = source[start + marker.len()..]
            .find(')')
            .map(|i| start + marker.len() + i)
            .ok_or(ControlError::Qwen4MetalBinding)?;
        let value: usize = source[start + marker.len()..end]
            .parse()
            .map_err(|_| ControlError::Qwen4MetalBinding)?;
        if value > 30 {
            return Err(ControlError::Qwen4MetalBinding);
        }
        cursor = end + 1;
    }
    Ok(())
}

/// Rewrite the production repeat argument into the shared control
/// binding and prepend the declaration (upstream metal_control.zig:21
/// pack).
pub fn pack(source: &str) -> Result<String, ControlError> {
    if source.contains("[[buffer(17)]]") {
        return Err(ControlError::Qwen4ControlBindingCollision);
    }
    let old = "constant uint& TF_REPEAT [[buffer(31)]]";
    if !source.contains(old) {
        return Err(ControlError::Qwen4ControlArgumentMissing);
    }
    let args = source.replace(old, "constant Qwen4Control& TF_CONTROL [[buffer(17)]]");
    let text = args.replace("TF_REPEAT", "TF_CONTROL.repeat");
    Ok(geometry_source::once(
        &text,
        "using namespace metal;\n",
        &format!("using namespace metal;\n{DECLARATION}"),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mock {
        index: std::cell::Cell<usize>,
        value: std::cell::Cell<u32>,
    }

    impl SetBytes for Mock {
        fn set_bytes(&self, bytes: &[u8], i: usize) {
            assert_eq!(bytes.len(), 4);
            self.index.set(i);
            self.value
                .set(u32::from_ne_bytes(bytes.try_into().expect("4 bytes")));
        }
    }

    #[test]
    fn the_constant_struct_and_encoder_share_slot_size_and_bytes() {
        // upstream metal_control.zig:33's test
        let mock = Mock {
            index: std::cell::Cell::new(0),
            value: std::cell::Cell::new(0),
        };
        bind(&mock, 0x12345678);
        assert_eq!(mock.index.get(), 17);
        assert_eq!(mock.value.get(), 0x12345678);
        assert_eq!(std::mem::size_of::<Params>(), 4);
        assert_eq!(std::mem::align_of::<Params>(), 4);
        let input = "using namespace metal;\nkernel void f(constant uint& TF_REPEAT [[buffer(31)]]) { x = TF_REPEAT; }";
        let output = pack(input).unwrap();
        audit(&output).unwrap();
        assert_eq!(audit(input), Err(ControlError::Qwen4MetalBinding));
        assert_eq!(audit("[[buffer(32)]]"), Err(ControlError::Qwen4MetalBinding));
        assert_eq!(audit("[[buffer(x)]]"), Err(ControlError::Qwen4MetalBinding));
        audit("[[buffer(0)]] [[buffer(30)]]").unwrap();
        assert!(output.contains(DECLARATION));
        assert!(output.contains("x = TF_CONTROL.repeat;"));
        assert!(!output.contains("buffer(31)"));
        assert_eq!(
            pack("[[buffer(17)]]"),
            Err(ControlError::Qwen4ControlBindingCollision)
        );
        assert_eq!(
            pack("changed"),
            Err(ControlError::Qwen4ControlArgumentMissing)
        );
    }
}
