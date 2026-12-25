//! A Responses socket's connection-local cache: the latest finished response
//! of each lane, under two byte budgets.
//!
//! Port of `zig/src/server/ws_cache.zig` (211 lines, 4 tests).

use serde_json::Value;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Upstream: `ws_cache.zig:6  pub const connection_budget`.
pub const CONNECTION_BUDGET: usize = 64 * 1024 * 1024;
/// Upstream: `ws_cache.zig:7  pub const global_budget`.
pub const GLOBAL_BUDGET: usize = 512 * 1024 * 1024;

/// One lane's latest response: its id and the complete message list a
/// continuation needs.
///
/// Upstream: `ws_cache.zig:10  pub const Entry`.
#[derive(Clone, Debug)]
pub struct Entry {
    pub id: String,
    pub lane: String,
    pub messages: Vec<Value>,
    /// The JSON text length of `messages`: what the entry counts against both
    /// budgets.
    pub size: usize,
}

/// The connection-local cache of a Responses socket.
///
/// Upstream: `ws_cache.zig:18  pub const Cache`.
pub struct Cache {
    /// The server-wide count every socket's cache adds to and takes from.
    pub global: Arc<AtomicUsize>,
    /// Lane name ("" for the default lane) to its entry, oldest first.
    lanes: Vec<Entry>,
    pub bytes: usize,
    pub connection_budget: usize,
    pub global_budget: usize,
}

impl Cache {
    /// A cache sharing `global` with the other sockets of the server.
    pub fn new(global: Arc<AtomicUsize>) -> Cache {
        Cache {
            global,
            lanes: Vec::new(),
            bytes: 0,
            connection_budget: CONNECTION_BUDGET,
            global_budget: GLOBAL_BUDGET,
        }
    }

    /// Caches `messages` as `lane`'s latest response `id`; false when it cannot
    /// fit, and the lane is then empty.
    ///
    /// Upstream: `ws_cache.zig:30  pub fn put`.
    pub fn put(&mut self, lane: &str, id: &str, messages: &[Value]) -> bool {
        let entry = copy(lane, id, messages);
        self.drop_lane(lane);
        while !self.fits(entry.size) {
            if self.lanes.is_empty() || self.hopeless(entry.size) {
                return false;
            }
            let oldest = self.lanes.remove(0);
            self.release(oldest.size);
        }
        self.lanes.push(entry);
        true
    }

    /// The cached response `id` in any lane.
    ///
    /// Upstream: `ws_cache.zig:47  pub fn find`.
    pub fn find(&self, id: &str) -> Option<&Entry> {
        self.lanes.iter().find(|e| e.id == id)
    }

    /// Frees the cached response `id`, when it is cached.
    ///
    /// Upstream: `ws_cache.zig:54  pub fn evict`.
    pub fn evict(&mut self, id: &str) {
        if let Some(at) = self.lanes.iter().position(|e| e.id == id) {
            let entry = self.lanes.remove(at);
            self.release(entry.size);
        }
    }

    /// Frees every entry and returns its bytes to the server-wide count.
    ///
    /// Upstream: `ws_cache.zig:61  pub fn deinit`.
    pub fn deinit(&mut self) {
        while let Some(entry) = self.lanes.pop() {
            self.release(entry.size);
        }
    }

    /// Reserves `size` on both budgets, or reserves nothing.
    ///
    /// Upstream: `ws_cache.zig:68  fn fits`.
    fn fits(&mut self, size: usize) -> bool {
        if size > self.connection_budget.saturating_sub(self.bytes.min(self.connection_budget)) {
            return false;
        }
        let mut now = self.global.load(Ordering::Relaxed);
        loop {
            if size > self.global_budget.saturating_sub(now.min(self.global_budget)) {
                return false;
            }
            match self.global.compare_exchange_weak(
                now,
                now + size,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => now = actual,
            }
        }
        self.bytes += size;
        true
    }

    /// Whether `size` cannot fit even with every entry of this connection
    /// freed, so evicting would gain nothing.
    ///
    /// Upstream: `ws_cache.zig:81  fn hopeless`.
    fn hopeless(&self, size: usize) -> bool {
        let others = self
            .global
            .load(Ordering::Relaxed)
            .saturating_sub(self.bytes);
        size > self.connection_budget || size > self.global_budget.saturating_sub(others)
    }

    fn release(&mut self, size: usize) {
        self.bytes -= size;
        self.global.fetch_sub(size, Ordering::Relaxed);
    }

    fn drop_lane(&mut self, lane: &str) {
        if let Some(at) = self.lanes.iter().position(|e| e.lane == lane) {
            let entry = self.lanes.remove(at);
            self.release(entry.size);
        }
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        self.deinit();
    }
}

/// A deep copy of the response into a new entry.
fn copy(lane: &str, id: &str, messages: &[Value]) -> Entry {
    let messages = messages.to_vec();
    let size = text_size(&messages);
    Entry {
        id: id.to_string(),
        lane: lane.to_string(),
        messages,
        size,
    }
}

/// The length of `json.dumps(messages)`, counted without building the text.
fn text_size(messages: &[Value]) -> usize {
    crate::json_write::dumps(&Value::Array(messages.to_vec())).len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A message list whose JSON text is `n` bytes long: one string of
    /// `n - 4` bytes.
    fn sized(n: usize) -> Vec<Value> {
        vec![json!("m".repeat(n - 4))]
    }

    /// Upstream: `ws_cache.zig:128  test "ws_cache: a lane's new response replaces its entry, and find, evict and deinit free bytes"`.
    #[test]
    fn ws_cache_a_lanes_new_response_replaces_its_entry_and_find_evict_and_deinit_free_bytes() {
        let global = Arc::new(AtomicUsize::new(0));
        let mut c = Cache::new(Arc::clone(&global));
        assert!(c.put("", "resp_1", &sized(100)));
        assert_eq!(c.find("resp_1").unwrap().size, 100);
        assert!(c.put("", "resp_2", &sized(40)));
        assert!(c.find("resp_1").is_none());
        assert_eq!(c.find("resp_2").unwrap().id, "resp_2");
        assert_eq!(global.load(Ordering::Relaxed), 40);
        assert!(c.put("side", "resp_3", &sized(60)));
        assert_eq!(c.find("resp_3").unwrap().lane, "side");
        assert_eq!(c.bytes, 100);
        c.evict("resp_2");
        c.evict("resp_missing");
        assert!(c.find("resp_2").is_none());
        assert_eq!(global.load(Ordering::Relaxed), 60);
        assert!(c.put("", "resp_4", &sized(10)));
        c.deinit();
        assert_eq!(global.load(Ordering::Relaxed), 0);
    }

    /// Upstream: `ws_cache.zig:150  test "ws_cache: entries are deep copies that outlive the caller's memory"`.
    #[test]
    fn ws_cache_entries_are_deep_copies_that_outlive_the_callers_memory() {
        let global = Arc::new(AtomicUsize::new(0));
        let mut c = Cache::new(Arc::clone(&global));
        let parsed: Vec<Value> =
            serde_json::from_str("[{\"role\":\"user\",\"content\":\"hi\"}]").unwrap();
        assert!(c.put("", "resp_1", &parsed));
        let e = c.find("resp_1").unwrap();
        assert_eq!(e.messages[0]["content"], json!("hi"));
        assert_eq!(
            e.size,
            "[{\"role\": \"user\", \"content\": \"hi\"}]".len()
        );
    }

    /// Upstream: `ws_cache.zig:169  test "ws_cache: the connection budget evicts other lanes oldest first, else refuses"`.
    #[test]
    fn ws_cache_the_connection_budget_evicts_other_lanes_oldest_first_else_refuses() {
        let global = Arc::new(AtomicUsize::new(0));
        let mut c = Cache::new(Arc::clone(&global));
        c.connection_budget = 100;
        assert!(c.put("a", "r_a", &sized(30)));
        assert!(c.put("b", "r_b", &sized(30)));
        assert!(c.put("c", "r_c", &sized(30)));
        assert!(c.put("a", "r_a2", &sized(30)));
        assert!(c.put("d", "r_d", &sized(30)));
        assert!(c.find("r_b").is_none());
        assert!(c.find("r_c").is_some() && c.find("r_a2").is_some() && c.find("r_d").is_some());
        assert!(c.put("e", "r_e", &sized(70)));
        assert!(c.find("r_c").is_none() && c.find("r_a2").is_none() && c.find("r_d").is_some());
        assert!(!c.put("d", "r_big", &sized(101)));
        assert!(c.find("r_d").is_none() && c.find("r_big").is_none() && c.find("r_e").is_some());
        assert_eq!(c.bytes, 70);
        assert!(c.put("f", "r_f", &sized(40)));
        assert!(c.find("r_e").is_none() && c.find("r_f").is_some());
        assert_eq!(global.load(Ordering::Relaxed), 40);
    }

    /// Upstream: `ws_cache.zig:194  test "ws_cache: the server-wide budget counts every socket's entries"`.
    #[test]
    fn ws_cache_the_server_wide_budget_counts_every_sockets_entries() {
        let global = Arc::new(AtomicUsize::new(0));
        let mut one = Cache::new(Arc::clone(&global));
        let mut two = Cache::new(Arc::clone(&global));
        one.global_budget = 100;
        two.global_budget = 100;
        assert!(one.put("", "r_1", &sized(60)));
        assert!(!two.put("", "r_2", &sized(50)));
        assert!(two.put("", "r_3", &sized(40)));
        assert_eq!(global.load(Ordering::Relaxed), 100);
        assert!(two.put("x", "r_4", &sized(40)));
        assert!(two.find("r_3").is_none() && one.find("r_1").is_some());
        one.deinit();
        assert_eq!(global.load(Ordering::Relaxed), 40);
        two.deinit();
        assert_eq!(global.load(Ordering::Relaxed), 0);
    }
}
