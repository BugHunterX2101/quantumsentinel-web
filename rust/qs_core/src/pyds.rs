// Additional terms under AGPL-3.0 section 7: see NOTICE
//! Python containers whose order the reference exposes: `dict` (insertion
//! order, an overwrite keeps its place, a pop and re-insert moves to the
//! end), `heapq` (the exact array layout CPython's C heap leaves), and an
//! interner that turns order-id strings into dense integers.

use std::collections::HashMap;

pub const NONE: u32 = u32::MAX;

/// A `dict` keyed by interned ids, with CPython's iteration order. Popped
/// entries leave tombstones that a compaction removes once they outnumber
/// the live ones, so every operation is O(1) amortised.
pub struct ODict<V: Copy> {
    entries: Vec<(u32, V, bool)>,
    pos: Vec<u32>,
    live: usize,
}

impl<V: Copy> ODict<V> {
    pub fn new() -> Self {
        ODict { entries: Vec::new(), pos: Vec::new(), live: 0 }
    }

    #[inline]
    fn slot(&self, key: u32) -> Option<usize> {
        match self.pos.get(key as usize) {
            Some(&p) if p != NONE => Some(p as usize),
            _ => None,
        }
    }

    #[inline]
    pub fn get(&self, key: u32) -> Option<V> {
        self.slot(key).map(|p| self.entries[p].1)
    }

    /// `d[key] = value`; returns the value it replaced.
    pub fn set(&mut self, key: u32, value: V) -> Option<V> {
        if let Some(p) = self.slot(key) {
            let old = self.entries[p].1;
            self.entries[p].1 = value;
            return Some(old);
        }
        if self.pos.len() <= key as usize {
            self.pos.resize(key as usize + 1, NONE);
        }
        self.pos[key as usize] = self.entries.len() as u32;
        self.entries.push((key, value, true));
        self.live += 1;
        None
    }

    /// `d.pop(key, None)`.
    pub fn pop(&mut self, key: u32) -> Option<V> {
        let p = self.slot(key)?;
        self.pos[key as usize] = NONE;
        self.entries[p].2 = false;
        self.live -= 1;
        let value = self.entries[p].1;
        if self.entries.len() > 64 && self.entries.len() > 2 * self.live {
            self.compact();
        }
        Some(value)
    }

    fn compact(&mut self) {
        self.entries.retain(|e| e.2);
        for (i, e) in self.entries.iter().enumerate() {
            self.pos[e.0 as usize] = i as u32;
        }
    }

    pub fn len(&self) -> usize {
        self.live
    }

    /// `list(d.items())`, in iteration order.
    pub fn items(&self) -> Vec<(u32, V)> {
        self.entries.iter().filter(|e| e.2).map(|e| (e.0, e.1)).collect()
    }
}

/// One `_inflight` entry: `(active_at, seq, order)`; seq is unique, so the
/// order itself is never compared.
pub type HeapItem = (f64, u64, u32);

/// Tuple `<` on `(active_at, seq, ...)`: the first unequal element decides.
#[inline]
fn lt(a: &HeapItem, b: &HeapItem) -> bool {
    if a.0 != b.0 {
        return a.0 < b.0;
    }
    a.1 < b.1
}

fn sift_down(heap: &mut [HeapItem], start: usize, mut pos: usize) {
    while pos > start {
        let parent = (pos - 1) >> 1;
        if !lt(&heap[pos], &heap[parent]) {
            break;
        }
        heap.swap(pos, parent);
        pos = parent;
    }
}

fn sift_up(heap: &mut [HeapItem], mut pos: usize) {
    let end = heap.len();
    let start = pos;
    let limit = end >> 1;
    while pos < limit {
        let mut child = 2 * pos + 1;
        if child + 1 < end && !lt(&heap[child], &heap[child + 1]) {
            child += 1;
        }
        heap.swap(child, pos);
        pos = child;
    }
    sift_down(heap, start, pos);
}

/// `heapq.heappush`.
pub fn heap_push(heap: &mut Vec<HeapItem>, item: HeapItem) {
    heap.push(item);
    let last = heap.len() - 1;
    sift_down(heap, 0, last);
}

/// `heapq.heappop` (the heap must be non-empty).
pub fn heap_pop(heap: &mut Vec<HeapItem>) -> HeapItem {
    let last = heap.pop().expect("heappop from an empty heap");
    if heap.is_empty() {
        return last;
    }
    let top = heap[0];
    heap[0] = last;
    sift_up(heap, 0);
    top
}

/// `heapq.heapify` (CPython's cache-friendly variant for large heaps builds
/// exactly the same heap, as its own comment says).
pub fn heapify(heap: &mut [HeapItem]) {
    let n = heap.len();
    for i in (0..n / 2).rev() {
        sift_up(heap, i);
    }
}

/// Order-id strings as dense integers, so the hot path compares and indexes
/// `u32`s. Equal strings get equal ids, which is the `==` the reference uses.
pub struct Interner {
    map: HashMap<Box<str>, u32>,
    strs: Vec<Box<str>>,
    rng: u64,
}

impl Interner {
    pub fn new(seed: u64) -> Self {
        Interner { map: HashMap::new(), strs: Vec::new(), rng: seed | 1 }
    }

    pub fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.map.get(s) {
            return id;
        }
        let id = self.strs.len() as u32;
        self.strs.push(s.into());
        self.map.insert(s.into(), id);
        id
    }

    pub fn lookup(&self, s: &str) -> Option<u32> {
        self.map.get(s).copied()
    }

    pub fn get(&self, id: u32) -> &str {
        &self.strs[id as usize]
    }

    pub fn len(&self) -> usize {
        self.strs.len()
    }

    /// A fresh id shaped like the reference's `uuid.uuid4().hex[:16]`: 16
    /// lowercase hex digits with the version digit '4' at index 12. The
    /// reference draws it from the OS; it is random there too, so only its
    /// shape and uniqueness are part of the behaviour.
    pub fn fresh_uuid(&mut self) -> u32 {
        loop {
            // splitmix64, seeded from os.urandom by the wrapper
            self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let mut s = format!("{:016x}", z);
            s.replace_range(12..13, "4");
            if self.lookup(&s).is_none() {
                return self.intern(&s);
            }
        }
    }
}
