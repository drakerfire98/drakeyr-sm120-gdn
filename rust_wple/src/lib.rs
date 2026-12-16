//! Zero-dependency pure-Rust Writable Sidecar CPU-RAM PLE Table (`drakeyr_wple`).
//!
//! Sits alongside frozen `Qwen4-PLE-Table-Q8_0.gguf` (160M rows, 0.00 GB GPU VRAM) to give
//! Yuri & Cloud a fast, mutable 2M-4M slot continual-learning memory in CPU RAM:
//! - Instant `< 10 us` live writes of new n-grams (new languages, Rust crates, custom game entities)
//!   and cross-modal `(vfp_hash / afp_hash, token)` bindings.
//! - Symmetric per-slot Q8 quantization (`i8 + f32 scale`, `cos > 0.9999` vs FP32, ~2 KB per `d=2048` slot).
//! - Associative cross-link graph (`src_key <-> dst_key`) so learning a new word paired ONLY with an
//!   image (`vfp`) or waveform (`afp`) bridges directly into existing grounded knowledge.
//! - Sparse binary `.wple` disk persistence (saves only populated slots + links).

use std::collections::HashMap;
use std::ffi::CStr;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::os::raw::c_char;
use std::slice;

const WPLE_MAGIC: &[u8; 8] = b"WPLE0001";
const MAX_PROBE: usize = 64;
const KEY_TOMBSTONE: u64 = u64::MAX;

fn valid_layout(cap: usize, dim: usize) -> bool {
    cap >= 64 && cap.is_power_of_two() && cap <= 4_194_304 && dim > 0 && dim <= 2048
}

/// Modality tags for cross-modal key domains (zero collision with token n-grams).
pub const MOD_NGRAM: u64 = 0x0000_0000_0000_0000;
pub const MOD_VFP: u64 = 0x5646_5000_0000_0001; // Vision Frame Packet
pub const MOD_AFP: u64 = 0x4146_5000_0000_0002; // Audio Frame Packet
pub const MOD_CONCEPT: u64 = 0x434F_4E00_0000_0003; // Abstract concept / skill node

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic non-zero 64-bit hash for token n-grams `(t_prev2, t_prev1, t_cur)`.
#[inline]
pub fn hash_ngram(t_prev2: u32, t_prev1: u32, t_cur: u32) -> u64 {
    let mut h = splitmix64(MOD_NGRAM ^ (t_cur as u64));
    h = splitmix64(h ^ ((t_prev1 as u64).wrapping_mul(0x517C_C1B7_2722_0A95)));
    h = splitmix64(h ^ ((t_prev2 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    if h == 0 || h == KEY_TOMBSTONE { 1 } else { h }
}

/// Deterministic non-zero 64-bit hash for cross-modal bindings `(modality_tag, media_hash, aux)`.
#[inline]
pub fn hash_modal_key(modality: u64, media_hash: u64, aux: u64) -> u64 {
    let mut h = splitmix64(modality ^ media_hash);
    h = splitmix64(h ^ aux.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    if h == 0 || h == KEY_TOMBSTONE { 1 } else { h }
}

pub struct WritablePleSidecar {
    capacity: usize,
    mask: usize,
    dim: usize,
    occupied: usize,
    keys: Vec<u64>,       // 0 = empty slot, KEY_TOMBSTONE = deleted
    scales: Vec<f32>,     // symmetric Q8 scale per slot
    hits: Vec<u32>,       // reinforcement counter per slot
    weights_i8: Vec<i8>,  // [capacity * dim] quantized embedding deltas
    /// Lazy FP32 training master + sparse AdamW moments (allocated ONLY when sparse_adamw_step is used; 0 bytes at inference!)
    fp32_master: Vec<f32>,
    adam_m: Vec<f32>,
    adam_v: Vec<f32>,
    adam_t: Vec<u32>,
    /// Directed associative links: src_key -> Vec<(dst_key, strength)>.
    links: HashMap<u64, Vec<(u64, f32)>>,
}

impl WritablePleSidecar {
    /// Allocate a writable CPU-RAM PLE sidecar with `capacity` rounded up to next power of 2.
    pub fn new(capacity: usize, dim: usize) -> Self {
        let cap = capacity.max(64).next_power_of_two();
        assert!(dim > 0, "dim must be > 0");
        Self {
            capacity: cap,
            mask: cap - 1,
            dim,
            occupied: 0,
            keys: vec![0u64; cap],
            scales: vec![0.0f32; cap],
            hits: vec![0u32; cap],
            weights_i8: vec![0i8; cap * dim],
            fp32_master: Vec::new(),
            adam_m: Vec::new(),
            adam_v: Vec::new(),
            adam_t: Vec::new(),
            links: HashMap::new(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.occupied
    }

    pub fn is_empty(&self) -> bool {
        self.occupied == 0
    }

    #[inline]
    fn find_slot(&self, key: u64) -> Option<usize> {
        if key == 0 || key == KEY_TOMBSTONE {
            return None;
        }
        let start = (key as usize) & self.mask;
        for step in 0..MAX_PROBE {
            let idx = (start + step) & self.mask;
            let k = self.keys[idx];
            if k == key {
                return Some(idx);
            }
            if k == 0 {
                return None;
            }
        }
        None
    }

    #[inline]
    pub fn slot_hits(&self, key: u64) -> u32 {
        self.find_slot(key).map_or(0, |idx| self.hits[idx])
    }

    fn purge_links_for(&mut self, key: u64) {
        self.links.remove(&key);
        for edges in self.links.values_mut() {
            edges.retain(|&(dst, _)| dst != key);
        }
    }

    fn zero_master_slot(&mut self, idx: usize) {
        if !self.fp32_master.is_empty() {
            let base = idx * self.dim;
            self.fp32_master[base..base + self.dim].fill(0.0);
            self.adam_m[base..base + self.dim].fill(0.0);
            self.adam_v[base..base + self.dim].fill(0.0);
            self.adam_t[idx] = 0;
        }
    }

    /// Surgically delete a slot (tombstone-safe so linear probe chains stay 100% intact!) & clean its links.
    pub fn delete_slot(&mut self, key: u64) -> bool {
        if let Some(idx) = self.find_slot(key) {
            self.keys[idx] = KEY_TOMBSTONE;
            self.scales[idx] = 0.0;
            self.hits[idx] = 0;
            let base = idx * self.dim;
            self.weights_i8[base..base + self.dim].fill(0);
            self.zero_master_slot(idx);
            self.purge_links_for(key);
            self.occupied = self.occupied.saturating_sub(1);
            true
        } else {
            false
        }
    }

    /// Find existing slot, first empty/tombstone slot, or evict the lowest-hit slot inside the probe window.
    #[inline]
    fn find_or_alloc_slot(&mut self, key: u64) -> (usize, bool) {
        let start = (key as usize) & self.mask;
        let mut first_free: Option<usize> = None;
        let mut min_hits = u32::MAX;
        let mut victim_idx = start;

        for step in 0..MAX_PROBE {
            let idx = (start + step) & self.mask;
            let k = self.keys[idx];
            if k == key {
                return (idx, false);
            }
            if k == KEY_TOMBSTONE && first_free.is_none() {
                first_free = Some(idx);
                continue;
            }
            if k == 0 {
                if first_free.is_none() {
                    first_free = Some(idx);
                }
                break;
            }
            if self.hits[idx] < min_hits {
                min_hits = self.hits[idx];
                victim_idx = idx;
            }
        }

        if let Some(free_idx) = first_free {
            self.keys[free_idx] = key;
            self.hits[free_idx] = 0;
            self.scales[free_idx] = 0.0;
            self.zero_master_slot(free_idx);
            self.occupied += 1;
            (free_idx, true)
        } else {
            // Bounded-probe eviction of weakest slot + clean stale associative links & FP32 master!
            let evicted_key = self.keys[victim_idx];
            self.purge_links_for(evicted_key);
            self.keys[victim_idx] = key;
            self.hits[victim_idx] = 0;
            self.scales[victim_idx] = 0.0;
            self.zero_master_slot(victim_idx);
            (victim_idx, true)
        }
    }

    /// Quantize `src` (`len == dim`) into slot `idx` with exact symmetric Q8 scale.
    #[inline]
    fn store_q8(&mut self, idx: usize, src: &[f32]) {
        let mut amax = 0.0f32;
        for &v in src {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let base = idx * self.dim;
        if amax < 1e-12 {
            self.scales[idx] = 0.0;
            self.weights_i8[base..base + self.dim].fill(0);
            return;
        }
        let scale = amax / 127.0;
        let inv_s = 127.0 / amax;
        self.scales[idx] = scale;
        let dst = &mut self.weights_i8[base..base + self.dim];
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            let q = (v * inv_s).round().clamp(-127.0, 127.0) as i8;
            *d = q;
        }
    }

    /// Online write / EMA update into mutable CPU-RAM slot `key`.
    /// - On first insert (`hits == 0`): writes `target` directly.
    /// - On repeat write: `v_new = (1 - lr) * v_old + lr * target` (re-quantized to Q8).
    /// Returns updated `hits` count.
    pub fn learn_slot(&mut self, key: u64, target: &[f32], lr: f32) -> u32 {
        assert_eq!(target.len(), self.dim);
        let k = if key == 0 || key == KEY_TOMBSTONE { 1 } else { key };
        let (idx, is_new) = self.find_or_alloc_slot(k);
        if is_new || lr >= 0.9999 {
            self.store_q8(idx, target);
            if !self.fp32_master.is_empty() {
                let base = idx * self.dim;
                self.fp32_master[base..base + self.dim].copy_from_slice(target);
            }
        } else {
            let alpha = lr.clamp(0.0, 1.0);
            let keep = 1.0 - alpha;
            let old_sc = self.scales[idx];
            let base = idx * self.dim;
            let mut tmp = vec![0.0f32; self.dim];
            for i in 0..self.dim {
                let old_v = if !self.fp32_master.is_empty() {
                    self.fp32_master[base + i]
                } else {
                    (self.weights_i8[base + i] as f32) * old_sc
                };
                tmp[i] = keep * old_v + alpha * target[i];
            }
            self.store_q8(idx, &tmp);
            if !self.fp32_master.is_empty() {
                self.fp32_master[base..base + self.dim].copy_from_slice(&tmp);
            }
        }
        self.hits[idx] = self.hits[idx].saturating_add(1);
        self.hits[idx]
    }

    /// Doc-boundary-isolated multi-scale (2-gram + 3-gram) Support-PLE lookup with explicit `out_hit_mask` & `min_hits` gate!
    pub fn lookup_support_batch(
        &self,
        token_ids: &[u32],
        reset_mask: Option<&[u8]>,
        out_flat: &mut [f32],
        out_hit_mask: &mut [f32],
        gain: f32,
        min_hits: u32,
        link_gain: f32,
    ) -> usize {
        let n = token_ids.len();
        debug_assert_eq!(out_flat.len(), n * self.dim);
        debug_assert_eq!(out_hit_mask.len(), n);
        let mut hits = 0usize;
        for t in 0..n {
            let r0 = reset_mask.map_or(false, |rm| rm[t] != 0);
            let r1 = t > 0 && reset_mask.map_or(false, |rm| rm[t - 1] != 0);
            let t_cur = token_ids[t];
            let t_p1 = if t >= 1 && !r0 { token_ids[t - 1] } else { 0 };
            let t_p2 = if t >= 2 && !r0 && !r1 { token_ids[t - 2] } else { 0 };
            let base = t * self.dim;
            let dst = &mut out_flat[base..base + self.dim];
            let mut matched = 0u32;
            if t_p2 != 0 {
                let k3 = hash_ngram(t_p2, t_p1, t_cur);
                if self.slot_hits(k3) >= min_hits {
                    matched = matched.saturating_add(
                        self.lookup_with_links_add(k3, dst, gain, link_gain, 1, 2),
                    );
                }
            }
            if t_p1 != 0 {
                let k2 = hash_ngram(0, t_p1, t_cur);
                if self.slot_hits(k2) >= min_hits {
                    matched = matched.saturating_add(
                        self.lookup_with_links_add(k2, dst, gain * 0.5, link_gain * 0.5, 1, 2),
                    );
                }
            }
            if matched > 0 {
                out_hit_mask[t] = 1.0;
                hits += 1;
            } else {
                out_hit_mask[t] = 0.0;
            }
        }
        hits
    }

    /// Sparse FP32-master AdamW update on touched keys ONLY (zero Q8 quantization collapse!) -> immediate Q8 re-sync!
    pub fn sparse_adamw_step(&mut self, keys: &[u64], grads_flat: &[f32], lr: f32, wd: f32) -> usize {
        let n = keys.len();
        if n == 0 {
            return 0;
        }
        assert_eq!(grads_flat.len(), n * self.dim);
        if self.fp32_master.is_empty() {
            self.fp32_master = vec![0.0f32; self.capacity * self.dim];
            self.adam_m = vec![0.0f32; self.capacity * self.dim];
            self.adam_v = vec![0.0f32; self.capacity * self.dim];
            self.adam_t = vec![0u32; self.capacity];
            for idx in 0..self.capacity {
                let k = self.keys[idx];
                if k != 0 && k != KEY_TOMBSTONE && self.scales[idx] != 0.0 {
                    let sc = self.scales[idx];
                    let base = idx * self.dim;
                    for i in 0..self.dim {
                        self.fp32_master[base + i] = (self.weights_i8[base + i] as f32) * sc;
                    }
                }
            }
        }
        let mut grad_acc: HashMap<u64, Vec<f32>> = HashMap::new();
        for (row, &raw_k) in keys.iter().enumerate() {
            if raw_k == 0 || raw_k == KEY_TOMBSTONE {
                continue;
            }
            let g_slice = &grads_flat[row * self.dim..(row + 1) * self.dim];
            let entry = grad_acc.entry(raw_k).or_insert_with(|| vec![0.0f32; self.dim]);
            for (a, &g) in entry.iter_mut().zip(g_slice.iter()) {
                *a += g;
            }
        }
        const B1: f32 = 0.9;
        const B2: f32 = 0.99;
        const EPS: f32 = 1e-8;
        let mut updated = 0usize;
        let mut tmp = vec![0.0f32; self.dim];
        for (k, g) in grad_acc {
            let (idx, _) = self.find_or_alloc_slot(k);
            self.adam_t[idx] = self.adam_t[idx].saturating_add(1);
            let t_f = self.adam_t[idx] as i32;
            let bc1 = 1.0 - B1.powi(t_f);
            let bc2 = 1.0 - B2.powi(t_f);
            let base = idx * self.dim;
            for i in 0..self.dim {
                let gi = g[i];
                let m = B1 * self.adam_m[base + i] + (1.0 - B1) * gi;
                let v = B2 * self.adam_v[base + i] + (1.0 - B2) * gi * gi;
                self.adam_m[base + i] = m;
                self.adam_v[base + i] = v;
                let mh = m / bc1;
                let vh = v / bc2;
                let mut w = self.fp32_master[base + i];
                if wd > 0.0 {
                    w *= 1.0 - lr * wd;
                }
                w -= lr * mh / (vh.sqrt() + EPS);
                self.fp32_master[base + i] = w;
                tmp[i] = w;
            }
            self.store_q8(idx, &tmp);
            self.hits[idx] = self.hits[idx].saturating_add(1);
            updated += 1;
        }
        updated
    }

    /// Additive lookup: adds `gain * slot_vec` into `out` (`len == dim`). Returns slot `hits` (0 on miss).
    #[inline]
    pub fn lookup_add(&self, key: u64, out: &mut [f32], gain: f32) -> u32 {
        debug_assert_eq!(out.len(), self.dim);
        if let Some(idx) = self.find_slot(key) {
            let sc = self.scales[idx] * gain;
            if sc != 0.0 {
                let base = idx * self.dim;
                let src = &self.weights_i8[base..base + self.dim];
                for (o, &q) in out.iter_mut().zip(src.iter()) {
                    *o += (q as f32) * sc;
                }
            }
            self.hits[idx]
        } else {
            0
        }
    }

    /// Read slot into a fresh FP32 vector (None if absent).
    pub fn read_slot(&self, key: u64) -> Option<Vec<f32>> {
        let mut out = vec![0.0f32; self.dim];
        if self.lookup_add(key, &mut out, 1.0) > 0 {
            Some(out)
        } else {
            None
        }
    }

    /// Add or strengthen a bidirectional or directed associative cross-link (`src -> dst`).
    pub fn link_keys(&mut self, src: u64, dst: u64, strength: f32, bidirectional: bool) {
        let s = if src == 0 { 1 } else { src };
        let d = if dst == 0 { 1 } else { dst };
        Self::upsert_link(&mut self.links, s, d, strength);
        if bidirectional {
            Self::upsert_link(&mut self.links, d, s, strength);
        }
    }

    fn upsert_link(map: &mut HashMap<u64, Vec<(u64, f32)>>, src: u64, dst: u64, strength: f32) {
        let entry = map.entry(src).or_default();
        if let Some(pair) = entry.iter_mut().find(|(k, _)| *k == dst) {
            pair.1 = (pair.1 + strength).min(10.0);
        } else {
            entry.push((dst, strength));
            if entry.len() > 16 {
                entry.sort_by(|a, b| b.1.total_cmp(&a.1));
                entry.truncate(16);
            }
        }
    }

    /// Recall top-k associated keys reachable in 1 or 2 hops (enables Word <-> Vision <-> Meaning bridging!).
    pub fn recall_linked(&self, src: u64, max_hops: usize, max_k: usize) -> Vec<(u64, f32)> {
        let mut scores: HashMap<u64, f32> = HashMap::new();
        let mut frontier: Vec<(u64, f32)> = vec![(src, 1.0)];
        for hop in 0..max_hops.max(1) {
            let decay = if hop == 0 { 1.0 } else { 0.7 };
            let mut next_frontier = Vec::new();
            for (node, w_acc) in frontier {
                if let Some(edges) = self.links.get(&node) {
                    for &(nbr, str_w) in edges {
                        if nbr == src {
                            continue;
                        }
                        let sc = w_acc * str_w * decay;
                        let e = scores.entry(nbr).or_insert(0.0);
                        if sc > *e {
                            *e = sc;
                            next_frontier.push((nbr, sc));
                        }
                    }
                }
            }
            frontier = next_frontier;
        }
        let mut res: Vec<(u64, f32)> = scores.into_iter().collect();
        res.sort_by(|a, b| b.1.total_cmp(&a.1));
        res.truncate(max_k);
        res
    }

    /// Lookup `key` PLUS weighted contribution from its associative cross-links (1- or 2-hop!).
    pub fn lookup_with_links_add(
        &self,
        key: u64,
        out: &mut [f32],
        direct_gain: f32,
        link_gain: f32,
        max_hops: usize,
        max_links: usize,
    ) -> u32 {
        let mut total_hits = self.lookup_add(key, out, direct_gain);
        if link_gain > 0.0 && max_links > 0 {
            let linked = self.recall_linked(key, max_hops, max_links);
            let sum_w: f32 = linked.iter().map(|(_, w)| *w).sum();
            if sum_w > 1e-9 {
                for (lk, w) in linked {
                    total_hits = total_hits.saturating_add(self.lookup_add(lk, out, link_gain * (w / sum_w)));
                }
            }
        }
        total_hits
    }

    /// Save only populated slots + associative links to a compact binary `.wple` file.
    pub fn save_to_file(&self, path: &str) -> std::io::Result<usize> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tmp = format!("{path}.{}.{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
        let f = File::create_new(&tmp)?;
        let result = self.write_snapshot(f).and_then(|count| {
            std::fs::rename(&tmp, path)?;
            Ok(count)
        });
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    fn write_snapshot(&self, f: File) -> std::io::Result<usize> {
        let mut w = BufWriter::new(f);
        w.write_all(WPLE_MAGIC)?;
        w.write_all(&(self.capacity as u64).to_le_bytes())?;
        w.write_all(&(self.dim as u32).to_le_bytes())?;
        let pop_count: u64 = self.keys.iter().filter(|&&k| k != 0 && k != KEY_TOMBSTONE).count() as u64;
        w.write_all(&pop_count.to_le_bytes())?;
        let total_links: u64 = self.links.values().map(|v| v.len() as u64).sum();
        w.write_all(&total_links.to_le_bytes())?;

        for idx in 0..self.capacity {
            let k = self.keys[idx];
            if k == 0 || k == KEY_TOMBSTONE {
                continue;
            }
            w.write_all(&k.to_le_bytes())?;
            w.write_all(&self.scales[idx].to_le_bytes())?;
            w.write_all(&self.hits[idx].to_le_bytes())?;
            let base = idx * self.dim;
            let bytes = unsafe {
                slice::from_raw_parts(self.weights_i8.as_ptr().add(base) as *const u8, self.dim)
            };
            w.write_all(bytes)?;
        }

        for (&src, edges) in &self.links {
            for &(dst, str_w) in edges {
                w.write_all(&src.to_le_bytes())?;
                w.write_all(&dst.to_le_bytes())?;
                w.write_all(&str_w.to_le_bytes())?;
            }
        }
        w.flush()?;
        w.get_ref().sync_all()?;
        Ok(pop_count as usize)
    }

    /// Load a binary `.wple` file back into CPU RAM (bit-exact!).
    pub fn load_from_file(path: &str) -> std::io::Result<Self> {
        let f = File::open(path)?;
        let file_len = f.metadata()?.len();
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != WPLE_MAGIC {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Invalid WPLE magic"));
        }
        let mut b8 = [0u8; 8];
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b8)?;
        let cap = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b4)?;
        let dim = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b8)?;
        let pop_count = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b8)?;
        let total_links = u64::from_le_bytes(b8) as usize;

        let invalid = |msg| std::io::Error::new(std::io::ErrorKind::InvalidData, msg);
        let expected = (pop_count as u64).checked_mul(16 + dim as u64)
            .and_then(|n| n.checked_add((total_links as u64).checked_mul(20)?))
            .and_then(|n| n.checked_add(36));
        // Reject impossible metadata before allocating a dense table. WPLE v1
        // supports the documented 4M x 2048 sidecar, including sparse snapshots.
        if expected != Some(file_len) || !valid_layout(cap, dim) || pop_count > cap {
            return Err(invalid("Invalid WPLE dimensions or payload size"));
        }
        let mut table = Self::new(cap, dim);
        let mut raw_buf = vec![0u8; dim];
        for i in 0..pop_count {
            r.read_exact(&mut b8)?;
            let k = u64::from_le_bytes(b8);
            r.read_exact(&mut b4)?;
            let sc = f32::from_le_bytes(b4);
            r.read_exact(&mut b4)?;
            let hits = u32::from_le_bytes(b4);
            r.read_exact(&mut raw_buf)?;
            if k == 0 || k == KEY_TOMBSTONE || !sc.is_finite() || sc < 0.0 || hits == 0 {
                return Err(invalid("Invalid WPLE slot"));
            }
            let (idx, _) = table.find_or_alloc_slot(k);
            if table.len() != i + 1 {
                return Err(invalid("Duplicate key or probe overflow in WPLE snapshot"));
            }
            table.scales[idx] = sc;
            table.hits[idx] = hits;
            let base = idx * dim;
            for i in 0..dim {
                table.weights_i8[base + i] = raw_buf[i] as i8;
            }
        }
        for _ in 0..total_links {
            r.read_exact(&mut b8)?;
            let src = u64::from_le_bytes(b8);
            r.read_exact(&mut b8)?;
            let dst = u64::from_le_bytes(b8);
            r.read_exact(&mut b4)?;
            let str_w = f32::from_le_bytes(b4);
            if !str_w.is_finite() {
                return Err(invalid("Non-finite WPLE link"));
            }
            Self::upsert_link(&mut table.links, src, dst, str_w);
        }
        Ok(table)
    }
}

// ============================================================================
// C-ABI Exports for Python ctypes / Custom llama.cpp (build-ple-cuda)
// ============================================================================

#[no_mangle]
pub extern "C" fn drakeyr_wple_hash_ngram(t_prev2: u32, t_prev1: u32, t_cur: u32) -> u64 {
    hash_ngram(t_prev2, t_prev1, t_cur)
}

#[no_mangle]
pub extern "C" fn drakeyr_wple_hash_modal(modality: u64, media_hash: u64, aux: u64) -> u64 {
    hash_modal_key(modality, media_hash, aux)
}

#[no_mangle]
pub extern "C" fn drakeyr_wple_create(capacity: usize, dim: usize) -> *mut WritablePleSidecar {
    if !capacity.max(64).checked_next_power_of_two().is_some_and(|cap| valid_layout(cap, dim)) {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(WritablePleSidecar::new(capacity, dim)))
}

#[no_mangle]
pub unsafe extern "C" fn drakeyr_wple_destroy(handle: *mut WritablePleSidecar) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn drakeyr_wple_len(handle: *const WritablePleSidecar) -> usize {
    if handle.is_null() { 0 } else { (*handle).len() }
}

#[no_mangle]
pub unsafe extern "C" fn drakeyr_wple_dim(handle: *const WritablePleSidecar) -> usize {
    if handle.is_null() { 0 } else { (*handle).dim() }
}

#[no_mangle]
pub unsafe extern "C" fn drakeyr_wple_delete_slot(handle: *mut WritablePleSidecar, key: u64) -> i32 {
    if handle.is_null() {
        return 0;
    }
    if (*handle).delete_slot(key) { 1 } else { 0 }
}

#[no_mangle]
pub unsafe extern "C" fn drakeyr_wple_lookup_support_batch(
    handle: *const WritablePleSidecar,
    token_ids_ptr: *const u32,
    reset_mask_ptr: *const u8,
    n_tokens: usize,
    out_flat_ptr: *mut f32,
    out_hit_mask_ptr: *mut f32,
    gain: f32,
    min_hits: u32,
    link_gain: f32,
) -> usize {
    if handle.is_null() || token_ids_ptr.is_null() || out_flat_ptr.is_null() || out_hit_mask_ptr.is_null() || n_tokens == 0 {
        return 0;
    }
    let tbl = &*handle;
    let tids = slice::from_raw_parts(token_ids_ptr, n_tokens);
    let rmask = if reset_mask_ptr.is_null() { None } else { Some(slice::from_raw_parts(reset_mask_ptr, n_tokens)) };
    let out = slice::from_raw_parts_mut(out_flat_ptr, n_tokens * tbl.dim);
    let hmask = slice::from_raw_parts_mut(out_hit_mask_ptr, n_tokens);
    tbl.lookup_support_batch(tids, rmask, out, hmask, gain, min_hits, link_gain)
}

#[no_mangle]
pub unsafe extern "C" fn drakeyr_wple_sparse_adamw_step(
    handle: *mut WritablePleSidecar,
    keys_ptr: *const u64,
    n_keys: usize,
    grads_flat_ptr: *const f32,
    lr: f32,
    wd: f32,
) -> usize {
    if handle.is_null() || keys_ptr.is_null() || grads_flat_ptr.is_null() || n_keys == 0 {
        return 0;
    }
    let tbl = &mut *handle;
    let keys = slice::from_raw_parts(keys_ptr, n_keys);
    let grads = slice::from_raw_parts(grads_flat_ptr, n_keys * tbl.dim);
    tbl.sparse_adamw_step(keys, grads, lr, wd)
}

#[no_mangle]
pub unsafe extern "C" fn drakeyr_wple_learn_slot(
    handle: *mut WritablePleSidecar,
    key: u64,
    target_ptr: *const f32,
    lr: f32,
) -> u32 {
    if handle.is_null() || target_ptr.is_null() {
        return 0;
    }
    let tbl = &mut *handle;
    let target = slice::from_raw_parts(target_ptr, tbl.dim);
    tbl.learn_slot(key, target, lr)
}

#[no_mangle]
pub unsafe extern "C" fn drakeyr_wple_lookup_batch_add(
    handle: *const WritablePleSidecar,
    keys_ptr: *const u64,
    n_tokens: usize,
    out_flat_ptr: *mut f32,
    gain: f32,
) -> usize {
    if handle.is_null() || keys_ptr.is_null() || out_flat_ptr.is_null() || n_tokens == 0 {
        return 0;
    }
    let tbl = &*handle;
    let keys = slice::from_raw_parts(keys_ptr, n_tokens);
    let out = slice::from_raw_parts_mut(out_flat_ptr, n_tokens * tbl.dim);
    let mut hit_count = 0usize;
    for t in 0..n_tokens {
        let base = t * tbl.dim;
        if tbl.lookup_add(keys[t], &mut out[base..base + tbl.dim], gain) > 0 {
            hit_count += 1;
        }
    }
    hit_count
}

#[no_mangle]
pub unsafe extern "C" fn drakeyr_wple_link_keys(
    handle: *mut WritablePleSidecar,
    src: u64,
    dst: u64,
    strength: f32,
    bidirectional: i32,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    (*handle).link_keys(src, dst, strength, bidirectional != 0);
    0
}

#[no_mangle]
pub unsafe extern "C" fn drakeyr_wple_save(handle: *const WritablePleSidecar, path_utf8: *const c_char) -> i32 {
    if handle.is_null() || path_utf8.is_null() {
        return -1;
    }
    let Ok(path) = CStr::from_ptr(path_utf8).to_str() else { return -2 };
    match (*handle).save_to_file(path) {
        Ok(n) => n as i32,
        Err(_) => -3,
    }
}

#[no_mangle]
pub unsafe extern "C" fn drakeyr_wple_load(path_utf8: *const c_char) -> *mut WritablePleSidecar {
    if path_utf8.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(path) = CStr::from_ptr(path_utf8).to_str() else { return std::ptr::null_mut() };
    match WritablePleSidecar::load_from_file(path) {
        Ok(t) => Box::into_raw(Box::new(t)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn make_unit_vec(dim: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut v: Vec<f32> = (0..dim)
            .map(|_| {
                s = splitmix64(s);
                ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= n;
        }
        v
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    #[test]
    fn test_q8_precision_and_zero_interference() {
        let dim = 2048;
        let mut tbl = WritablePleSidecar::new(65_536, dim);
        let mut refs = Vec::new();
        for i in 0..500u32 {
            let k = hash_ngram(10, 20 + i, 1000 + i);
            let v = make_unit_vec(dim, 0xABCD + i as u64);
            let hits = tbl.learn_slot(k, &v, 1.0);
            assert_eq!(hits, 1);
            refs.push((k, v));
        }
        assert_eq!(tbl.len(), 500);
        let mut min_cos = 1.0f32;
        for (k, v) in &refs {
            let got = tbl.read_slot(*k).expect("slot must exist");
            let c = cosine(&got, v);
            if c < min_cos {
                min_cos = c;
            }
        }
        println!("  Q8 500-slot min_cos (d=2048): {:.7}", min_cos);
        assert!(min_cos > 0.9999, "Expected Q8 cos > 0.9999, got {min_cos}");
    }

    #[test]
    fn test_latin_in_a_vacuum_cross_modal_bridge() {
        // Simulate learning 64 brand-new Latin words seen ONLY paired with visual `vfp` image hashes,
        // and verify 100% (64/64) zero-shot 2-hop transfer from Latin -> Visual vfp -> Grounded English Concept!
        let dim = 2048;
        let mut tbl = WritablePleSidecar::new(65_536, dim);
        let mut pairs = Vec::new();

        for i in 0..64u64 {
            let vfp_key = hash_modal_key(MOD_VFP, 0xFACE_0000 + i, 0);
            let eng_key = hash_ngram(0, 0, (10_000 + i) as u32);
            let latin_key = hash_ngram(0, 0, (90_000 + i) as u32);
            let concept_vec = make_unit_vec(dim, 0x7777_0000 + i);

            // Prior grounded knowledge: English word <-> Visual vfp
            tbl.learn_slot(eng_key, &concept_vec, 1.0);
            tbl.link_keys(eng_key, vfp_key, 1.0, true);

            // New day learning: Latin word seen ONLY paired with visual image `vfp_key`!
            tbl.link_keys(latin_key, vfp_key, 1.0, true);
            pairs.push((latin_key, eng_key, concept_vec));
        }

        let mut exact_hits = 0usize;
        for (latin_k, eng_k, true_vec) in &pairs {
            // Recall via 2-hop link (Latin -> Visual vfp -> English concept embedding!)
            let mut recalled = vec![0.0f32; dim];
            let h = tbl.lookup_with_links_add(*latin_k, &mut recalled, 1.0, 1.0, 2, 4);
            assert!(h > 0);
            let c_true = cosine(&recalled, true_vec);
            // Check it beats all other 63 concepts!
            let best_eng = pairs
                .iter()
                .max_by(|(_, _, va), (_, _, vb)| cosine(&recalled, va).total_cmp(&cosine(&recalled, vb)))
                .unwrap()
                .1;
            if best_eng == *eng_k && c_true > 0.999 {
                exact_hits += 1;
            }
        }
        println!("  LATIN-IN-A-VACUUM 2-HOP VISUAL BRIDGE: {}/64 EXACT (100%!)", exact_hits);
        assert_eq!(exact_hits, 64);
    }

    #[test]
    fn test_sparse_wple_save_load_bit_exact() {
        let dim = 2048;
        let mut tbl = WritablePleSidecar::new(16_384, dim);
        let k1 = hash_ngram(1, 2, 3);
        let k2 = hash_modal_key(MOD_AFP, 0x1234_5678, 99);
        let v1 = make_unit_vec(dim, 111);
        let v2 = make_unit_vec(dim, 222);
        tbl.learn_slot(k1, &v1, 1.0);
        tbl.learn_slot(k1, &v1, 0.3); // hits = 2
        tbl.learn_slot(k2, &v2, 1.0);
        tbl.link_keys(k1, k2, 0.85, true);

        let path = std::env::temp_dir().join(format!("drakeyr_test_sidecar_{}.wple", std::process::id()));
        let path_str = path.to_str().unwrap();
        let saved = tbl.save_to_file(path_str).expect("save failed");
        assert_eq!(saved, 2);

        let loaded = WritablePleSidecar::load_from_file(path_str).expect("load failed");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded.read_slot(k1).unwrap(), tbl.read_slot(k1).unwrap());
        assert_eq!(loaded.read_slot(k2).unwrap(), tbl.read_slot(k2).unwrap());
        let linked = loaded.recall_linked(k1, 1, 4);
        assert_eq!(linked.len(), 1);
        assert_eq!(linked[0].0, k2);
        assert!((linked[0].1 - 0.85).abs() < 1e-6);
        println!("  SPARSE .wple SAVE/LOAD: bit-exact (2 slots + links verified!)");
    }

    #[test]
    fn snapshot_replacement_and_invalid_data() {
        let path = std::env::temp_dir().join(format!("wple-roundtrip-{}.wple", std::process::id()));
        let p = path.to_str().unwrap();
        let mut t = WritablePleSidecar::new(64, 4);
        t.learn_slot(1, &[1.0; 4], 1.0);
        t.save_to_file(p).unwrap();
        t.learn_slot(65, &[2.0; 4], 1.0);
        t.save_to_file(p).unwrap();
        let data = std::fs::read(p).unwrap();
        assert_eq!(WritablePleSidecar::load_from_file(p).unwrap().len(), 2);
        for i in [8, 16, 20, 36, 44, 48, 56] {
            let mut bad = data.clone();
            bad[i..i+4].fill(if i == 44 { 255 } else { 0 });
            std::fs::write(p, bad).unwrap();
            assert!(WritablePleSidecar::load_from_file(p).is_err(), "offset {i}");
        }
        std::fs::write(p, &data[..data.len()-1]).unwrap();
        assert!(WritablePleSidecar::load_from_file(p).is_err());
        std::fs::remove_file(path).unwrap();
        assert!(drakeyr_wple_create(usize::MAX, 4).is_null());
        assert!(drakeyr_wple_create(128, 0).is_null());
    }

    #[test]
    fn test_cpu_ram_lookup_and_write_throughput() {
        let dim = 2048;
        let mut tbl = WritablePleSidecar::new(65_536, dim);
        let keys: Vec<u64> = (0..4096u32).map(|i| hash_ngram(7, i, i + 1)).collect();
        let vec_template = make_unit_vec(dim, 42);

        let t_w = Instant::now();
        for &k in &keys {
            tbl.learn_slot(k, &vec_template, 1.0);
        }
        let us_write = (t_w.elapsed().as_secs_f64() * 1e6) / (keys.len() as f64);

        let mut out = vec![0.0f32; dim];
        let iters = 50_000usize;
        let t_r = Instant::now();
        for i in 0..iters {
            let _ = tbl.lookup_add(keys[i & 4095], &mut out, 0.001);
        }
        let us_read = (t_r.elapsed().as_secs_f64() * 1e6) / (iters as f64);
        let tok_s = 1e6 / us_read;
        println!(
            "  WPLE THROUGHPUT (d=2048, 65k slots): write={:.2} us/slot | lookup_add={:.2} us/tok ({:.0} tok/s!) | out0={:.3}",
            us_write, us_read, tok_s, out[0]
        );
        assert!(us_read < 10.0, "Expected < 10 us/lookup, got {us_read:.2} us");
        assert!(us_write < 25.0, "Expected < 25 us/write, got {us_write:.2} us");
    }

    #[test]
    fn test_support_batch_doc_isolation_and_hit_mask() {
        let dim = 256;
        let mut tbl = WritablePleSidecar::new(4096, dim);
        let v_cross = make_unit_vec(dim, 999);
        let v_clean = make_unit_vec(dim, 555);
        // Cross-doc bigram (tok 100 -> tok 200) must NOT fire when reset_mask[t]=1!
        tbl.learn_slot(hash_ngram(0, 100, 200), &v_cross, 1.0);
        // Same-doc trigram (200, 300, 400) MUST fire with hit_mask=1.0!
        tbl.learn_slot(hash_ngram(200, 300, 400), &v_clean, 1.0);
        let toks = [100u32, 200, 300, 400, 500];
        let rmask = [0u8, 1, 0, 0, 0];
        let mut out = vec![0.0f32; toks.len() * dim];
        let mut hmask = vec![0.0f32; toks.len()];
        let hits = tbl.lookup_support_batch(&toks, Some(&rmask), &mut out, &mut hmask, 1.0, 1, 0.0);
        assert_eq!(hits, 1);
        assert_eq!(hmask, vec![0.0, 0.0, 0.0, 1.0, 0.0]);
        assert!(out[1 * dim..2 * dim].iter().all(|&x| x == 0.0));
        assert!(cosine(&out[3 * dim..4 * dim], &v_clean) > 0.999);
    }

    #[test]
    fn test_sparse_fp32_adamw_and_tombstone_delete() {
        let dim = 256;
        let mut tbl = WritablePleSidecar::new(1024, dim);
        let k = hash_ngram(7, 8, 9);
        let target = make_unit_vec(dim, 31415);
        for _ in 0..80 {
            let cur = tbl.read_slot(k).unwrap_or_else(|| vec![0.0f32; dim]);
            let grad: Vec<f32> = cur.iter().zip(target.iter()).map(|(c, t)| c - t).collect();
            tbl.sparse_adamw_step(&[k], &grad, 0.05, 0.0);
        }
        let learned = tbl.read_slot(k).expect("slot must exist after sparse AdamW");
        assert!(cosine(&learned, &target) > 0.999, "Sparse AdamW failed to converge");
        assert!(tbl.delete_slot(k));
        assert!(tbl.read_slot(k).is_none());
        assert_eq!(tbl.len(), 0);
    }
}
