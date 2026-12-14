//! A lesson's read rows written out for offline study
//! (TF_SLIDE_POCKET_DUMP=dir): inputs, labels and examples.
//!
//! Port of `zig/src/living/pocket_dump.zig` (40 lines).

use std::fs;
use std::io;
use std::path::Path;

use crate::pocket::Buffers;

/// Writes `bytes` to `path`.
fn put(path: &Path, bytes: &[u8]) -> io::Result<()> {
    fs::write(path, bytes)
}

/// Pocket `p`'s read rows under `dir` for `tag`: bf16 [read, slots, D], then
/// their labels and examples as text.
///
/// Upstream: `pocket_dump.zig:14  pub fn write`.
///
/// # Errors
/// A file that cannot be written.
pub fn write(p: &Buffers, dir: &str, tag: usize, d: usize) -> io::Result<()> {
    let dir = Path::new(dir);
    let rows: Vec<u8> = p.rows.iter().flat_map(|v| v.to_ne_bytes()).collect();
    put(&dir.join(format!("fact-{tag}-rows.bf16")), &rows)?;

    let mut text = format!("{} {}", p.moe.len(), d);
    for l in &p.moe {
        text.push_str(&format!(" {l}"));
    }
    text.push('\n');
    let mut exs: usize = 0;
    for l in &p.labels {
        let ex = p.pick_read(l.ex as usize).expect("a labelled read").ex;
        let key: i32 = match l.key {
            Some(k) => k as i32,
            None => -1,
        };
        text.push_str(&format!(
            "{} {} {} {} {} {}\n",
            l.kind as u8,
            key,
            l.ex,
            l.row,
            ex.ids[l.row as usize],
            if l.row > 0 {
                ex.ids[l.row as usize - 1]
            } else {
                0
            }
        ));
        exs = exs.max(l.ex as usize + 1);
    }
    put(&dir.join(format!("fact-{tag}-labels.txt")), text.as_bytes())?;

    text.clear();
    for i in 0..exs {
        let got = p.pick_read(i).expect("a read example");
        let ex = got.ex;
        text.push_str(&format!(
            "{i} {} {} {} {} {}",
            got.kind as u8,
            ex.start,
            ex.decide,
            ex.subject,
            ex.value
        ));
        for id in ex.ids {
            text.push_str(&format!(" {id}"));
        }
        text.push('\n');
    }
    put(&dir.join(format!("fact-{tag}-examples.txt")), text.as_bytes())?;
    eprintln!(
        "slide pocket: the lesson's {} read rows written to {} for study",
        p.labels.len(),
        dir.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lesson_examples::{Example, Owned};
    use crate::pocket::{Key, Label};
    use crate::pocket_fit::Kind;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn folder() -> std::path::PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "tensorfold-pocket-dump-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&p).expect("a temp folder");
        p
    }

    /// Upstream has no walk; this one pins the three files' contents.
    #[test]
    fn the_read_rows_are_written() {
        let ids = [7u32, 8, 9, 10];
        let ex = Example {
            ids: &ids,
            start: 3,
            decide: 2,
            subject: 1,
            value: 3,
            ..Example::default()
        };
        let mut p = Buffers::new(2, 1, 1);
        p.moe.push(5);
        p.answered.push(Owned::from(&ex));
        p.rows.extend_from_slice(&[1u16, 2, 3, 4]);
        p.labels.push(Label {
            kind: Kind::Fact,
            key: Some(Key::Subject),
            ex: 0,
            row: 1,
        });
        let dir = folder();
        write(&p, dir.to_str().unwrap(), 3, 2).expect("written");
        let rows = fs::read(dir.join("fact-3-rows.bf16")).expect("rows");
        assert_eq!(rows.len(), 4 * 2);
        let labels = fs::read_to_string(dir.join("fact-3-labels.txt")).expect("labels");
        assert_eq!(labels, "1 2 5\n0 1 0 1 8 7\n");
        let examples = fs::read_to_string(dir.join("fact-3-examples.txt")).expect("examples");
        assert_eq!(examples, "0 0 3 2 1 3 7 8 9 10\n");
        fs::remove_dir_all(&dir).expect("cleanup");
    }
}
