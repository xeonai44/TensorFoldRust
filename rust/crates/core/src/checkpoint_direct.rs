//! A layer loader's tensors read past the page cache (direct_gather), the
//! next layer on a thread while one packs.
//!
//! Port of `zig/src/core/checkpoint_direct.zig` (350 lines). The port drops
//! the allocator, stores names as owned `String`s instead of borrowing the
//! checkpoint's hash keys (upstream's slot borrows them), and replaces
//! upstream's comptime-reflection `walk` with the [`Repoint`] trait: `Tensor`,
//! `Option`, `Vec`, slices and arrays already walk themselves, and a loader's
//! own struct implements `Repoint` by delegating its tensor-bearing fields.
//! Upstream's `layerAt(fmt, i, next)` format string uses `{d}` as Zig does,
//! expanded here by [`format_index`].

use std::collections::HashMap;
use std::ffi::CString;
use std::path::Path;
use std::sync::Arc;

use crate::checkpoint::{Checkpoint, CopiedSlice, Copies};
use crate::direct_gather::{self as gather, Source, View};
use crate::Tensor;

/// Upstream: `Slot` (checkpoint_direct.zig:10) — one prefix's tensors: their
/// names, their views (repointed at the copies), and the copies by name.
struct Slot<'a> {
    prefix: String,
    names: Vec<String>,
    views: Vec<View<'a>>,
    /// Each view's address in the mapping, before the read repointed it.
    mapped: Vec<usize>,
    /// The copies by mapped address (repoint).
    moved: Moved,
    /// The copies by full name (installed into `Checkpoint.copies`).
    copies: Arc<Copies>,
}

impl<'a> Default for Slot<'a> {
    fn default() -> Slot<'a> {
        Slot {
            prefix: String::new(),
            names: Vec::new(),
            views: Vec::new(),
            mapped: Vec::new(),
            moved: Moved::default(),
            copies: Arc::new(Copies::new()),
        }
    }
}

impl Slot<'_> {
    fn clear(&mut self) {
        self.prefix.clear();
        self.names.clear();
        self.views.clear();
        self.mapped.clear();
        self.moved.clear();
        self.copies = Arc::new(Copies::new());
    }
}

/// The copies by mapped address: the lookup `repoint` walks. Upstream:
/// `Slot.moved` (checkpoint_direct.zig:18).
#[derive(Clone, Debug, Default)]
pub struct Moved {
    entries: HashMap<usize, CopiedSlice>,
}

impl Moved {
    fn insert(&mut self, mapped: usize, bytes: &[u8]) {
        self.entries.insert(mapped, CopiedSlice::from_slice(bytes));
    }

    fn copy_at(&self, mapped: usize) -> Option<&'static [u8]> {
        self.entries.get(&mapped).map(CopiedSlice::slice)
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

/// A value whose tensors can take the current layer's copies. Upstream:
/// `walk` (checkpoint_direct.zig:146), which reflects over any Zig value;
/// Rust has no field reflection, so containers implement this trait and a
/// loader's own struct delegates to its fields.
pub trait Repoint {
    /// Move every tensor reachable from `self` onto its copy in `moved`;
    /// one not in the layer keeps the mapping.
    fn repoint(&mut self, moved: &Moved);
}

impl Repoint for Tensor<'_> {
    fn repoint(&mut self, moved: &Moved) {
        if !self.data.is_empty() {
            if let Some(copy) = moved.copy_at(self.data.as_ptr() as usize) {
                self.data = copy;
            }
        }
    }
}

impl<T: Repoint> Repoint for Option<T> {
    fn repoint(&mut self, moved: &Moved) {
        if let Some(v) = self {
            v.repoint(moved);
        }
    }
}

impl<T: Repoint> Repoint for Vec<T> {
    fn repoint(&mut self, moved: &Moved) {
        for v in self {
            v.repoint(moved);
        }
    }
}

impl<T: Repoint> Repoint for [T] {
    fn repoint(&mut self, moved: &Moved) {
        for v in self {
            v.repoint(moved);
        }
    }
}

impl<T: Repoint, const N: usize> Repoint for [T; N] {
    fn repoint(&mut self, moved: &Moved) {
        for v in self {
            v.repoint(moved);
        }
    }
}

/// Off (every call a no-op) with TF_LOAD_DIRECT=0, no readers, off Linux,
/// or more shards than one read draws on. Upstream: `Layers`
/// (checkpoint_direct.zig:31).
pub struct Layers<'a> {
    ck: Option<&'a Checkpoint>,
    sources: Vec<Source<'a>>,
    pair: gather::Pair,
    // each read fills the next slot and the pair's next arena: a slot's
    // views point into its own arena
    slots: [Slot<'a>; 2],
    at: usize, // the slot the next read fills
    ahead: bool, // slots[at ^ 1] is being read by the pair's thread
    current: Option<usize>, // the slot `enter` handed out last
}

impl<'a> Layers<'a> {
    /// Upstream: `Layers.init` (checkpoint_direct.zig:43), with upstream's
    /// Linux and `TF_LOAD_DIRECT` gate.
    pub fn init(ck: &'a Checkpoint, readers: usize) -> Layers<'a> {
        let active = cfg!(target_os = "linux") && gather::enabled();
        Self::with_active(ck, readers, active)
    }

    /// The gate seam: `active` overrides the OS/`TF_LOAD_DIRECT` decision
    /// while keeping the reader-count and shard-count checks, so the walks
    /// can exercise the loader on a host where upstream's gate is closed.
    pub fn init_with(ck: &'a Checkpoint, readers: usize, active: bool) -> Layers<'a> {
        Self::with_active(ck, readers, active)
    }

    fn with_active(ck: &'a Checkpoint, readers: usize, active: bool) -> Layers<'a> {
        let mut l = Layers {
            ck: None,
            sources: Vec::new(),
            pair: gather::Pair::init(readers),
            slots: [Slot::default(), Slot::default()],
            at: 0,
            ahead: false,
            current: None,
        };
        let files: Vec<(&Path, &[u8])> = ck.files().collect();
        if !active || readers == 0 || files.len() > gather::MAX_SOURCES {
            return l;
        }
        let mut sources = Vec::with_capacity(files.len());
        for (path, memory) in files {
            use std::os::unix::ffi::OsStrExt;
            let Ok(path) = CString::new(path.as_os_str().as_bytes()) else {
                return l;
            };
            sources.push(Source { path, memory });
        }
        l.sources = sources;
        l.ck = Some(ck);
        l
    }

    /// Upstream: `Layers.on` (checkpoint_direct.zig:53).
    pub fn on(&self) -> bool {
        self.ck.is_some()
    }

    /// `prefix`'s tensors as the copies `get` returns (read now unless read
    /// ahead), and `next`'s read begun. Upstream: `Layers.enter`
    /// (checkpoint_direct.zig:58).
    pub fn enter(&mut self, prefix: &str, next: Option<&str>) -> Result<(), crate::direct_gather::Error> {
        let Some(ck) = self.ck else {
            return Ok(());
        };
        ck.set_copies(None);
        let name = format!("{}{}", ck.scope, prefix);
        self.pair.wait()?;
        let ahead_slot = 1 - self.at;
        let mut idx = ahead_slot;
        if !self.ahead || self.slots[ahead_slot].prefix != name {
            idx = self.collect(prefix);
            {
                let Layers {
                    pair,
                    sources,
                    slots,
                    ..
                } = self;
                pair.read(sources, &mut slots[idx].views[..])?;
            }
        }
        self.ahead = false;
        let copies = {
            let slot = &mut self.slots[idx];
            slot.moved.clear();
            let mut copies: Copies = HashMap::with_capacity(slot.names.len());
            for ((name, addr), view) in slot
                .names
                .iter()
                .zip(slot.mapped.iter())
                .zip(slot.views.iter())
            {
                let bytes = view.bytes();
                copies.insert(name.clone(), CopiedSlice::from_slice(bytes));
                slot.moved.insert(*addr, bytes);
            }
            Arc::new(copies)
        };
        self.slots[idx].copies = Arc::clone(&copies);
        ck.set_copies(Some(copies));
        self.current = Some(idx);
        // the slot read ahead into held the layer before this one: its bytes
        // are on the device
        let Some(next) = next else {
            return Ok(());
        };
        let next_idx = self.collect(next);
        {
            let Layers {
                pair,
                sources,
                slots,
                ..
            } = self;
            pair.start(sources, &mut slots[next_idx].views[..], None)?;
        }
        self.ahead = true;
        Ok(())
    }

    /// The tensors `get` returns from the mapping again (a layer too large
    /// to read whole), after any read under way. Upstream: `Layers.mapped`
    /// (checkpoint_direct.zig:83).
    pub fn mapped(&mut self) {
        let Some(ck) = self.ck else {
            return;
        };
        let _ = self.pair.wait();
        self.ahead = false;
        ck.set_copies(None);
        self.current = None;
    }

    /// `enter` on `fmt`'s prefix for layer `i`, with layer `next`'s read
    /// begun (none on the last). Upstream: `Layers.layerAt`
    /// (checkpoint_direct.zig:92).
    pub fn layer_at(
        &mut self,
        fmt: &str,
        i: usize,
        next: Option<usize>,
    ) -> Result<(), crate::direct_gather::Error> {
        if self.ck.is_none() {
            return Ok(());
        }
        let next_name = next.map(|j| format_index(fmt, j));
        let name = format_index(fmt, i);
        self.enter(&name, next_name.as_deref())
    }

    /// The tensors in `v` (a pointer: fields, unions, optionals, arrays,
    /// slices) moved onto the current layer's copies. Upstream:
    /// `Layers.repoint` (checkpoint_direct.zig:100).
    pub fn repoint<T: Repoint + ?Sized>(&self, v: &mut T) {
        if let Some(idx) = self.current {
            v.repoint(&self.slots[idx].moved);
        }
    }

    /// `v` (layer `i` of `n`, mapped before the loop) on its copies:
    /// layerAt, then repoint. Upstream: `Layers.moved`
    /// (checkpoint_direct.zig:105).
    pub fn moved<T: Repoint + Clone>(
        &mut self,
        v: &mut T,
        fmt: &str,
        i: usize,
        n: usize,
    ) -> Result<T, crate::direct_gather::Error> {
        let next = if i + 1 < n { Some(i + 1) } else { None };
        self.layer_at(fmt, i, next)?;
        self.repoint(v);
        Ok(v.clone())
    }

    /// Upstream: `Layers.deinit` (checkpoint_direct.zig:111).
    pub fn deinit(&mut self) {
        self.pair.deinit();
        if let Some(ck) = self.ck {
            ck.set_copies(None);
        }
        for slot in &mut self.slots {
            slot.clear();
        }
        self.current = None;
        self.ahead = false;
    }

    /// The next slot holding `prefix`'s names and mapped views; only the
    /// checkpoint's indexes are read. Upstream: `Layers.collect`
    /// (checkpoint_direct.zig:118).
    fn collect(&mut self, prefix: &str) -> usize {
        let ck = self.ck.expect("layers active");
        let idx = self.at;
        self.at = 1 - self.at;
        let full = format!("{}{}", ck.scope, prefix);
        let slot = &mut self.slots[idx];
        slot.prefix = full.clone();
        slot.names.clear();
        slot.views.clear();
        slot.copies = Arc::new(Copies::new());
        slot.mapped.clear();
        slot.moved.clear();
        for name in ck.names() {
            if !name.starts_with(&full) {
                continue;
            }
            let Some(t) = ck.mapped_tensor(name) else {
                continue;
            };
            slot.names.push(name.to_string());
            slot.views.push(View::new(t.data));
        }
        let mapped: Vec<usize> = slot
            .views
            .iter()
            .map(|v| v.bytes().as_ptr() as usize)
            .collect();
        slot.mapped = mapped;
        idx
    }
}

impl Drop for Layers<'_> {
    fn drop(&mut self) {
        self.deinit();
    }
}

/// Zig's `"{d}"` format in `layerAt`/`moved` (checkpoint_direct.zig:95).
fn format_index(fmt: &str, i: usize) -> String {
    fmt.replace("{d}", &i.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct_gather::Error as GatherError;
    use crate::DType;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> TempDir {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tf-checkpoint-direct-{name}-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// A safetensors image of U8 tensors, one per name, each `bytes` long
    /// and filled from its index. Upstream: `testImage`
    /// (checkpoint_direct.zig:176).
    fn test_image(names: &[&str], bytes: usize) -> Vec<u8> {
        let mut header = String::from("{");
        for (i, n) in names.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{n}\":{{\"dtype\":\"U8\",\"shape\":[{bytes}],\"data_offsets\":[{},{}]}}",
                i * bytes,
                (i + 1) * bytes
            ));
        }
        header.push('}');
        let mut out = vec![0u8; 8 + header.len() + names.len() * bytes];
        out[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
        out[8..8 + header.len()].copy_from_slice(header.as_bytes());
        for (i, b) in out[8 + header.len()..].iter_mut().enumerate() {
            *b = (i * 31 + i / bytes) as u8;
        }
        out
    }

    struct Held<'a> {
        a: Tensor<'a>,
        more: Vec<Tensor<'a>>,
        maybe: Option<Tensor<'a>>,
    }

    impl Repoint for Held<'_> {
        fn repoint(&mut self, moved: &Moved) {
            self.a.repoint(moved);
            self.more.repoint(moved);
            self.maybe.repoint(moved);
        }
    }

    /// Upstream: `each layer's tensors come back as copies off the mapping,
    /// the same bytes, read ahead or not` (checkpoint_direct.zig:193).
    #[test]
    fn each_layers_tensors_come_back_as_copies_off_the_mapping_the_same_bytes_read_ahead_or_not() {
        let tmp = TempDir::new("layers");
        let shards: [&[&str]; 2] = [
            &["layers.0.a", "layers.1.a", "head"],
            &["layers.0.b", "layers.1.b", "layers.10.a"],
        ];
        for (i, names) in shards.iter().enumerate() {
            let image = test_image(names, 3 * 4096 + 17);
            fs::write(tmp.path.join(format!("model-{i}.safetensors")), image).unwrap();
        }
        let ck = Checkpoint::open(&tmp.path).unwrap();
        let all = [
            "layers.0.a",
            "layers.0.b",
            "layers.1.a",
            "layers.1.b",
            "layers.10.a",
            "head",
        ];
        let mapped: Vec<&[u8]> = all
            .iter()
            .map(|n| ck.mapped_tensor(n).unwrap().data)
            .collect();
        // init_with keeps the loader on for the walk off Linux; production
        // init applies the OS/TF_LOAD_DIRECT gate.
        let mut l = Layers::init_with(&ck, 3, true);
        assert!(l.on());
        // layer 0 read now, 1 read ahead, 10 named out of order (its read
        // ahead is for another prefix)
        type Step<'a> = (&'a str, Option<&'a str>, &'a [&'a str], &'a [usize]);
        let steps: [Step; 3] = [
            (
                "layers.0.",
                Some("layers.1."),
                &["layers.0.a", "layers.0.b"],
                &[0, 1],
            ),
            (
                "layers.1.",
                Some("layers.2."),
                &["layers.1.a", "layers.1.b"],
                &[2, 3],
            ),
            ("layers.10.", None, &["layers.10.a"], &[4]),
        ];
        for (prefix, next, names, idxs) in steps {
            l.enter(prefix, next).unwrap();
            for (n, m) in names.iter().zip(idxs.iter()) {
                let t = ck.get(n).unwrap();
                assert_ne!(t.data.as_ptr(), mapped[*m].as_ptr());
                assert_eq!(t.data, mapped[*m]);
            }
            // a name outside the layer stays on the mapping
            assert_eq!(ck.get("head").unwrap().data.as_ptr(), mapped[5].as_ptr());
        }
        assert_eq!(ck.unused(), 0);
    }

    /// Upstream: `layerAt names a layer and the next; repoint moves a
    /// map-first loader's views onto the same copies`
    /// (checkpoint_direct.zig:241).
    #[test]
    fn layer_at_names_a_layer_and_the_next_repoint_moves_a_map_first_loaders_views_onto_the_same_copies() {
        let tmp = TempDir::new("repoint");
        let names = ["layers.0.a", "layers.0.b", "layers.1.a", "layers.1.b", "head"];
        let image = test_image(&names, 2 * 4096 + 5);
        fs::write(tmp.path.join("model.safetensors"), image).unwrap();
        let ck = Checkpoint::open(&tmp.path).unwrap();
        let mut map: Vec<Held> = Vec::new();
        for i in 0..2 {
            let b = ck.get(&format!("layers.{i}.b")).unwrap();
            let a = ck.get(&format!("layers.{i}.a")).unwrap();
            map.push(Held {
                a,
                more: vec![b],
                maybe: Some(ck.get("head").unwrap()),
            });
        }
        let mapped: [[&[u8]; 2]; 2] = [
            [map[0].a.data, map[0].more[0].data],
            [map[1].a.data, map[1].more[0].data],
        ];
        let mut l = Layers::init_with(&ck, 2, true);
        assert!(l.on());
        for (i, m) in map.iter_mut().enumerate() {
            l.layer_at("layers.{d}.", i, if i == 0 { Some(1) } else { None })
                .unwrap();
            l.repoint(m);
            assert!(
                m.a.data.as_ptr() != mapped[i][0].as_ptr()
                    && m.more[0].data.as_ptr() != mapped[i][1].as_ptr()
            );
            assert_eq!(m.a.data, mapped[i][0]);
            assert_eq!(m.more[0].data, mapped[i][1]);
            // the same copies `get` hands out, and a tensor outside the layer
            // stays on the mapping
            let got = ck.get(&format!("layers.{i}.a")).unwrap();
            assert_eq!(got.data.as_ptr(), m.a.data.as_ptr());
            assert_eq!(
                ck.get("head").unwrap().data.as_ptr(),
                m.maybe.as_ref().unwrap().data.as_ptr()
            );
        }
    }

    /// Upstream: `mapped puts a layer back on the mapping between read
    /// layers, the next one read again` (checkpoint_direct.zig:280).
    #[test]
    fn mapped_puts_a_layer_back_on_the_mapping_between_read_layers_the_next_one_read_again() {
        let tmp = TempDir::new("mapped");
        let names = ["layers.0.a", "layers.1.a", "layers.2.a"];
        let image = test_image(&names, 2 * 4096 + 9);
        fs::write(tmp.path.join("model.safetensors"), image).unwrap();
        let ck = Checkpoint::open(&tmp.path).unwrap();
        let mapped: Vec<&[u8]> = names
            .iter()
            .map(|n| ck.get(n).unwrap().data)
            .collect();
        let mut l = Layers::init_with(&ck, 2, true);
        assert!(l.on());
        // layer 0 read with layer 1's read ahead begun, then layer 1 kept on
        // the mapping, then layer 2 read
        l.enter("layers.0.", Some("layers.1.")).unwrap();
        assert!(ck.get("layers.0.a").unwrap().data.as_ptr() != mapped[0].as_ptr());
        l.mapped();
        assert_eq!(ck.get("layers.1.a").unwrap().data.as_ptr(), mapped[1].as_ptr());
        l.enter("layers.2.", None).unwrap();
        let two = ck.get("layers.2.a").unwrap();
        assert!(two.data.as_ptr() != mapped[2].as_ptr());
        assert_eq!(two.data, mapped[2]);
        l.mapped();
        assert_eq!(ck.get("layers.2.a").unwrap().data.as_ptr(), mapped[2].as_ptr());
    }

    /// Upstream: `a shard shortened after open stops the layer it cuts with
    /// EndOfFile, the layer before it read` (checkpoint_direct.zig:310).
    #[test]
    fn a_shard_shortened_after_open_stops_the_layer_it_cuts_with_end_of_file_the_layer_before_it_read() {
        let tmp = TempDir::new("shortened");
        let names = ["layers.0.a", "layers.1.a", "head"];
        let image = test_image(&names, 3 * 4096 + 17);
        fs::write(tmp.path.join("model.safetensors"), image).unwrap();
        let ck = Checkpoint::open(&tmp.path).unwrap();
        let mut l = Layers::init_with(&ck, 2, true);
        assert!(l.on());
        // the file now ends on a 4 KiB boundary inside layers.1.a (no mapped
        // byte past it is touched)
        let at: u64 = {
            let shard = ck.shards().next().unwrap();
            let (_, e) = shard
                .entries
                .iter()
                .find(|(n, _)| n == "layers.1.a")
                .unwrap();
            (shard.data + e.start) as u64
        };
        {
            let file = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(tmp.path.join("model.safetensors"))
                .unwrap();
            file.set_len((at + 1).next_multiple_of(4096)).unwrap();
        }
        l.enter("layers.0.", None).unwrap();
        assert_eq!(ck.get("layers.0.a").unwrap().data.len(), 3 * 4096 + 17);
        assert_eq!(l.enter("layers.1.", None), Err(GatherError::EndOfFile));
    }

    /// Upstream: `TF_LOAD_DIRECT off or no readers leaves every call a
    /// no-op` (checkpoint_direct.zig:338).
    #[test]
    fn tf_load_direct_off_or_no_readers_leaves_every_call_a_no_op() {
        let ck = Checkpoint::empty();
        // no readers, even with the gate forced open
        let mut l = Layers::init_with(&ck, 0, true);
        assert!(!l.on());
        // TF_LOAD_DIRECT=0 / off Linux: init's gate closed
        let mut off = Layers::init_with(&ck, 2, false);
        assert!(!off.on());
        assert!(!Layers::init(&ck, 0).on());
        for l in [&mut l, &mut off] {
            l.enter("layers.0.", Some("layers.1.")).unwrap();
            l.layer_at("layers.{d}.", 0, Some(1)).unwrap();
            let mut t = Tensor {
                dtype: DType::U8,
                shape: &[],
                data: b"x",
            };
            l.repoint(&mut t);
            assert_eq!(t.data, b"x");
            assert!(!ck.copies_active());
        }
    }
}
