#![allow(dead_code)] // SessionManager is infrastructure for B5 (HTTP server)

use lomm_kernel::Backend;

struct Entry {
    key: String,
    backend: Box<dyn Backend>,
    access_seq: u64,
}

/// LRU session manager. Holds up to `capacity` loaded backends.
/// Evicts the least recently used when a new model exceeds that limit.
pub struct SessionManager {
    capacity: usize,
    entries: Vec<Entry>,
    seq: u64,
}

impl SessionManager {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "capacity must be > 0");
        Self { capacity, entries: Vec::new(), seq: 0 }
    }

    fn next_seq(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }

    /// Insert an already-loaded backend under `key`.
    /// Replaces any existing entry with the same key.
    /// Evicts the LRU entry if inserting would exceed capacity.
    pub fn insert(&mut self, key: String, backend: Box<dyn Backend>) {
        // Replace existing key.
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            let mut old = self.entries.remove(pos);
            old.backend.unload();
        }

        // Evict LRU if at capacity.
        if self.entries.len() >= self.capacity {
            let oldest = self.entries.iter()
                .enumerate()
                .min_by_key(|(_, e)| e.access_seq)
                .map(|(i, _)| i)
                .unwrap();
            let mut evicted = self.entries.remove(oldest);
            evicted.backend.unload();
            eprintln!("[session] evicted '{}'", evicted.key);
        }

        let seq = self.next_seq();
        self.entries.push(Entry { key, backend, access_seq: seq });
    }

    /// Returns a reference to the backend and marks it as most-recently used.
    pub fn get(&mut self, key: &str) -> Option<&dyn Backend> {
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            self.entries[pos].access_seq = self.next_seq();
            Some(self.entries[pos].backend.as_ref())
        } else {
            None
        }
    }

    pub fn contains(&self, key: &str) -> bool {
        self.entries.iter().any(|e| e.key == key)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use lomm_kernel::{LoadParams, backend::mock::MockBackend};

    fn loaded_mock() -> Box<dyn Backend> {
        let mut b = MockBackend::new(vec![]);
        b.load(Path::new("x"), Path::new("y"), LoadParams::default()).unwrap();
        Box::new(b)
    }

    #[test]
    fn insert_and_retrieve() {
        let mut s = SessionManager::new(2);
        s.insert("a".into(), loaded_mock());
        assert!(s.contains("a"));
        assert_eq!(s.len(), 1);
        assert!(s.get("a").is_some());
    }

    #[test]
    fn evicts_lru_when_over_capacity() {
        let mut s = SessionManager::new(2);
        s.insert("a".into(), loaded_mock()); // seq=1
        s.insert("b".into(), loaded_mock()); // seq=2
        // "a" is LRU — inserting "c" should evict it.
        s.insert("c".into(), loaded_mock()); // evicts "a"
        assert!(!s.contains("a"), "expected 'a' to be evicted");
        assert!(s.contains("b"));
        assert!(s.contains("c"));
        assert_eq!(s.len(), 2);
    }

    #[test]
    fn get_promotes_to_mru() {
        let mut s = SessionManager::new(2);
        s.insert("a".into(), loaded_mock()); // seq=1
        s.insert("b".into(), loaded_mock()); // seq=2
        s.get("a");                          // "a" seq → 3, "b" is now LRU
        s.insert("c".into(), loaded_mock()); // evicts "b"
        assert!(s.contains("a"));
        assert!(!s.contains("b"), "expected 'b' to be evicted");
        assert!(s.contains("c"));
    }

    #[test]
    fn inserting_duplicate_key_replaces_entry() {
        let mut s = SessionManager::new(2);
        s.insert("a".into(), loaded_mock());
        s.insert("a".into(), loaded_mock()); // replace
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn get_missing_key_returns_none() {
        let mut s = SessionManager::new(2);
        assert!(s.get("missing").is_none());
    }
}
