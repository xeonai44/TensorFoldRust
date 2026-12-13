use super::value::{Seq, Value};
use std::cell::RefCell;
use std::rc::Rc;

/// A list, or a shared concatenation or slice of lists.
///
/// Upstream: `sequence.zig:6  pub const List`.
#[derive(Debug)]
pub struct List<'a> {
    pub items: Vec<Value<'a>>,
    pub seq: Seq,
    pub range: [i64; 3],
    pub left: Option<Rc<List<'a>>>,
    pub right: Option<Rc<List<'a>>>,
    pub start: usize,
    pub len: usize,
    flat: RefCell<Option<Rc<[Value<'a>]>>>,
}
impl<'a> Default for List<'a> {
    fn default() -> List<'a> {
        List {
            items: Vec::new(),
            seq: Seq::List,
            range: [0, 0, 1],
            left: None,
            right: None,
            start: 0,
            len: 0,
            flat: RefCell::new(None),
        }
    }
}
impl<'a> List<'a> {
    /// A flat list of `items` of one sequence kind (upstream constructs the
    /// struct literal; the memo stays private).
    pub fn new(items: Vec<Value<'a>>, seq: Seq) -> List<'a> {
        List {
            items,
            seq,
            ..List::default()
        }
    }

    /// A range view carrying Python's `range(start, end, step)` and its
    /// materialized items.
    pub fn range(items: Vec<Value<'a>>, start: i64, end: i64, step: i64) -> List<'a> {
        List {
            items,
            seq: Seq::Range,
            range: [start, end, step],
            ..List::default()
        }
    }

    /// The elements the list shows.
    pub fn count(&self) -> usize {
        if self.left.is_none() {
            self.items.len()
        } else {
            self.len
        }
    }
    pub fn at(&self, index: usize) -> Value<'a> {
        let mut node = self;
        let mut i = index;
        loop {
            if let Some(items) = &*node.flat.borrow() {
                return items[i].clone();
            }
            let Some(left) = &node.left else {
                return node.items[i].clone();
            };
            if let Some(right) = &node.right {
                if i < left.count() {
                    node = left;
                } else {
                    i -= left.count();
                    node = right;
                }
            } else {
                i += node.start;
                node = left;
            }
        }
    }
    pub fn concat(l: &Rc<List<'a>>, r: &Rc<List<'a>>) -> Rc<List<'a>> {
        let size = l.count() + r.count();
        Rc::new(List {
            seq: l.seq,
            left: Some(Rc::clone(l)),
            right: Some(Rc::clone(r)),
            len: size,
            ..List::default()
        })
    }
    pub fn slice(l: &Rc<List<'a>>, start: usize, end: usize) -> Rc<List<'a>> {
        assert!(
            start <= end && end <= l.count(),
            "{start}..{end} of {}",
            l.count()
        );
        Rc::new(List {
            seq: if l.seq == Seq::Tuple {
                Seq::Tuple
            } else {
                Seq::List
            },
            left: Some(Rc::clone(l)),
            start,
            len: end - start,
            ..List::default()
        })
    }
    pub fn values(&self) -> Rc<[Value<'a>]> {
        if let Some(items) = &*self.flat.borrow() {
            return Rc::clone(items);
        }
        if self.left.is_none() {
            return self.items.clone().into();
        }
        struct Job<'n, 'a> {
            node: &'n List<'a>,
            start: usize,
            end: usize,
            dest: usize,
        }
        let mut output = vec![Value::Missing; self.count()];
        let mut pending = vec![Job {
            node: self,
            start: 0,
            end: self.count(),
            dest: 0,
        }];
        while let Some(job) = pending.pop() {
            if job.start == job.end {
                continue;
            }
            let node = job.node;
            let items = node.flat.borrow().clone();
            let items = items.or_else(|| {
                if node.left.is_none() {
                    Some(node.items.clone().into())
                } else {
                    None
                }
            });
            if let Some(items) = items {
                output[job.dest..][..job.end - job.start]
                    .clone_from_slice(&items[job.start..job.end]);
            } else if let Some(right) = &node.right {
                let left = node.left.as_ref().expect("a left link");
                let split = left.count();
                if job.end > split {
                    pending.push(Job {
                        node: right,
                        start: job.start.saturating_sub(split),
                        end: job.end - split,
                        dest: job.dest + split.saturating_sub(job.start),
                    });
                }
                if job.start < split {
                    pending.push(Job {
                        node: left,
                        start: job.start,
                        end: job.end.min(split),
                        dest: job.dest,
                    });
                }
            } else {
                let left = node.left.as_ref().expect("a left link");
                pending.push(Job {
                    node: left,
                    start: node.start + job.start,
                    end: node.start + job.end,
                    dest: job.dest,
                });
            }
        }
        let output: Rc<[Value<'a>]> = output.into();
        *self.flat.borrow_mut() = Some(Rc::clone(&output));
        output
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn ints(v: &[i64]) -> Rc<List<'static>> {
        Rc::new(List {
            items: v.iter().copied().map(Value::Int).collect(),
            ..List::default()
        })
    }
    #[test]
    fn concatenation_and_slicing_resolve_in_order() {
        let a = ints(&[1, 2, 3]);
        let b = ints(&[4, 5]);
        let joined = List::concat(&a, &b);
        assert_eq!(joined.count(), 5);
        let all = joined.values();
        let got: Vec<i64> = all
            .iter()
            .map(|v| match v {
                Value::Int(i) => *i,
                _ => panic!("an int"),
            })
            .collect();
        assert_eq!(got, [1, 2, 3, 4, 5]);
        assert!(matches!(joined.at(3), Value::Int(4)));

        let part = List::slice(&joined, 1, 4);
        assert_eq!(part.count(), 3);
        assert!(matches!(part.at(0), Value::Int(2)));
        assert!(matches!(part.at(2), Value::Int(4)));
        assert_eq!(part.values().len(), 3);
    }
}
