// Additional terms under AGPL-3.0 section 7: see NOTICE
//! Python containers whose order the reference exposes: `dict` (insertion
//! order, an overwrite keeps its place, a pop and re-insert moves to the
//! end), `heapq` (the exact array layout CPython's C heap leaves), and an
//! interner that turns order-id strings into dense integers.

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
///
/// The texts lie one after another in one buffer, and an open-addressing
/// table of `(hash tag, id)` finds them. A feed gives nearly every event its
/// own id, so an allocation per id would cost more than the replay itself.
/// The hash is keyed with the run's random seed: a feed cannot be written to
/// make its ids collide.
pub struct Interner {
    text: String,
    /// Where each id's text ends; it starts where the one before ends.
    ends: Vec<usize>,
    /// Power-of-two sized; `NONE` marks a free slot.
    table: Vec<(u32, u32)>,
    key: u64,
    rng: u64,
}

/// The 128-bit product, folded to 64 bits.
#[inline]
fn fold(a: u64, b: u64) -> u64 {
    let p = a as u128 * b as u128;
    p as u64 ^ (p >> 64) as u64
}

impl Interner {
    /// An interner with room for `n` ids before its table grows.
    pub fn new(seed: u64, n: usize) -> Self {
        let slots = (n.max(8) * 2).next_power_of_two();
        Interner {
            text: String::with_capacity(n * 16),
            ends: Vec::with_capacity(n),
            table: vec![(0, NONE); slots],
            key: fold(seed ^ 0x9E37_79B9_7F4A_7C15, 0xBF58_476D_1CE4_E5B9) | 1,
            rng: seed | 1,
        }
    }

    #[inline]
    fn hash(&self, s: &str) -> u64 {
        let mut h = self.key ^ s.len() as u64;
        let mut chunks = s.as_bytes().chunks_exact(8);
        for c in &mut chunks {
            let w = u64::from_le_bytes(c.try_into().expect("8 bytes"));
            h = fold(h ^ w, 0xA076_1D64_78BD_642F ^ self.key);
        }
        let mut tail = [0u8; 8];
        let rest = chunks.remainder();
        tail[..rest.len()].copy_from_slice(rest);
        fold(h ^ u64::from_le_bytes(tail), 0xE703_7ED1_A0B4_28DB ^ self.key)
    }

    /// The id of `s`, or the free slot where it belongs.
    #[inline]
    fn find(&self, s: &str, hash: u64) -> Result<u32, usize> {
        let mask = self.table.len() - 1;
        let tag = (hash >> 32) as u32;
        let mut slot = hash as usize & mask;
        loop {
            let (t, id) = self.table[slot];
            if id == NONE {
                return Err(slot);
            }
            if t == tag && self.get(id) == s {
                return Ok(id);
            }
            slot = (slot + 1) & mask;
        }
    }

    pub fn intern(&mut self, s: &str) -> u32 {
        let hash = self.hash(s);
        let slot = match self.find(s, hash) {
            Ok(id) => return id,
            Err(slot) => slot,
        };
        let id = self.ends.len() as u32;
        self.text.push_str(s);
        self.ends.push(self.text.len());
        self.table[slot] = ((hash >> 32) as u32, id);
        if self.ends.len() * 4 > self.table.len() * 3 {
            self.grow();
        }
        id
    }

    #[cold]
    fn grow(&mut self) {
        let slots = self.table.len() * 2;
        self.table = vec![(0, NONE); slots];
        for id in 0..self.ends.len() as u32 {
            let hash = self.hash(self.get(id));
            let mut slot = hash as usize & (slots - 1);
            while self.table[slot].1 != NONE {
                slot = (slot + 1) & (slots - 1);
            }
            self.table[slot] = ((hash >> 32) as u32, id);
        }
    }

    pub fn lookup(&self, s: &str) -> Option<u32> {
        self.find(s, self.hash(s)).ok()
    }

    #[inline]
    pub fn get(&self, id: u32) -> &str {
        let i = id as usize;
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.text[start..self.ends[i]]
    }

    pub fn len(&self) -> usize {
        self.ends.len()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interner_gives_equal_strings_equal_ids() {
        for seed in [0, 1, u64::MAX, 20261226] {
            let mut ids = Interner::new(seed, 0); // grows from its smallest size
            let mut seen = std::collections::HashMap::new();
            for k in 0..5000u32 {
                // every length from 0 to 40, shared prefixes, repeats, NULs and non-ASCII text
                let s = match k % 4 {
                    0 => format!("syn-7-{}", k % 1500),
                    1 => "\0".repeat((k % 41) as usize),
                    2 => format!("{}\u{e9}{}", "x".repeat((k % 17) as usize), k % 900),
                    _ => format!("P{:08}", k),
                };
                let next = seen.len() as u32;
                let want = *seen.entry(s.clone()).or_insert(next);
                assert_eq!(ids.lookup(&s), if want == next { None } else { Some(want) });
                assert_eq!(ids.intern(&s), want);
                assert_eq!(ids.get(want), s);
            }
            assert_eq!(ids.len(), seen.len());
            for (s, id) in &seen {
                assert_eq!((ids.lookup(s), ids.get(*id)), (Some(*id), s.as_str()));
            }
        }
    }
}
