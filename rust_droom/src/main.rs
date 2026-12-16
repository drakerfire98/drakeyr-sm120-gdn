//! drakeyr_droom — Zero-dependency pure-Rust NVMe Dynamic Concept Rooms (`.droom`),
//! Always-Hot 64B RAM Centroid Index, LRU Bounded Hot/Warm/Cold Demand Loader (Zero OOM!),
//! 4-Track Streaming Coherence x Topic-Closeness Ground Loop, and Generalized High-Valence Self.

use std::collections::{HashMap, VecDeque};
use std::env;
use std::ffi::{c_int, c_void, CString};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Zero-Dependency Win32 Dynamic FFI to drakeyr_nvcodec.dll (0% SM NVENC/NVDEC!)
// ---------------------------------------------------------------------------
#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const i8) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *mut c_void;
}

type FnNvEncHost = unsafe extern "C" fn(*const u8, u32, u32, u32, c_int, c_int, *mut *mut u8, *mut usize) -> c_int;
type FnNvDecHost = unsafe extern "C" fn(*const u8, usize, u32, u32, *mut u8, u32, *mut u32) -> c_int;
type FnNvFree    = unsafe extern "C" fn(*mut u8, usize);

pub struct NvCodecBridge {
    enc_fn: FnNvEncHost,
    dec_fn: FnNvDecHost,
    free_fn: FnNvFree,
}

impl NvCodecBridge {
    #[cfg(windows)]
    pub fn try_load() -> Option<Self> {
        let mut cands: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = env::current_exe() {
            if let Some(d) = exe.parent() {
                cands.push(d.join("drakeyr_nvcodec.dll"));
                cands.push(d.join("..").join("..").join("build").join("drakeyr_nvcodec.dll"));
            }
        }
        cands.push(PathBuf::from(r"C:\Users\neoga\.gemini\antigravity\scratch\drakeyr-sm120-gdn\build\drakeyr_nvcodec.dll"));
        cands.push(PathBuf::from("drakeyr_nvcodec.dll"));
        for p in cands {
            if let Some(s) = p.to_str() {
                if let Ok(cs) = CString::new(s) {
                    let h = unsafe { LoadLibraryA(cs.as_ptr()) };
                    if !h.is_null() {
                        let p_enc = unsafe { GetProcAddress(h, b"drakeyr_nvcodec_encode_host_yuv444\0".as_ptr() as *const i8) };
                        let p_dec = unsafe { GetProcAddress(h, b"drakeyr_nvcodec_decode_host_yuv444\0".as_ptr() as *const i8) };
                        let p_fre = unsafe { GetProcAddress(h, b"drakeyr_nvcodec_free\0".as_ptr() as *const i8) };
                        if !p_enc.is_null() && !p_dec.is_null() && !p_fre.is_null() {
                            return Some(Self {
                                enc_fn: unsafe { std::mem::transmute(p_enc) },
                                dec_fn: unsafe { std::mem::transmute(p_dec) },
                                free_fn: unsafe { std::mem::transmute(p_fre) },
                            });
                        }
                    }
                }
            }
        }
        None
    }
    #[cfg(not(windows))]
    pub fn try_load() -> Option<Self> { None }

    pub fn encode_tile(&self, yuv444: &[u8], w: u32, h: u32, lossless: bool, qp: i32) -> Option<Vec<u8>> {
        if yuv444.len() != (3 * w as usize * h as usize) { return None; }
        let mut ptr_out: *mut u8 = ptr::null_mut();
        let mut len_out: usize = 0;
        let rc = unsafe { (self.enc_fn)(yuv444.as_ptr(), w, h, 1, if lossless { 1 } else { 0 }, qp, &mut ptr_out, &mut len_out) };
        if rc != 0 || ptr_out.is_null() || len_out == 0 { return None; }
        let mut out = Vec::with_capacity(4 + len_out);
        out.extend_from_slice(b"HEVC");
        out.extend_from_slice(unsafe { std::slice::from_raw_parts(ptr_out, len_out) });
        unsafe { (self.free_fn)(ptr_out, len_out) };
        Some(out)
    }

    pub fn decode_tile(&self, stored: &[u8], w: u32, h: u32) -> Option<Vec<u8>> {
        if stored.len() <= 4 || &stored[..4] != b"HEVC" { return None; }
        let bs = &stored[4..];
        let mut dst = vec![0u8; 3 * w as usize * h as usize];
        let mut n_dec: u32 = 0;
        let rc = unsafe { (self.dec_fn)(bs.as_ptr(), bs.len(), w, h, dst.as_mut_ptr(), 1, &mut n_dec) };
        if rc != 0 || n_dec == 0 { return None; }
        Some(dst)
    }
}

fn synth_room_yuv444(room_id: u32, lang_mask: u32, centroid: &[i8; 64]) -> Vec<u8> {
    // Realistic 256x256 3-plane 2D YUV444 visual tile (196,608 B -> >=144 Blackwell NVENC hardware min!)
    const W: usize = 256;
    const H: usize = 256;
    let mut y = vec![24u8; W * H];
    let u = vec![(96 + ((lang_mask & 15) * 8) as u8).min(240); W * H];
    let v = vec![(112 + ((room_id % 8) * 10) as u8).min(240); W * H];
    for (i, &c) in centroid.iter().enumerate() {
        let r0 = (i / 8) * 32;
        let c0 = (i % 8) * 32;
        let yv = ((c as i32 + 128) as u8).clamp(16, 240);
        for dy in 4..28 {
            for dx in 4..28 {
                y[(r0 + dy) * W + (c0 + dx)] = yv;
            }
        }
    }
    let mut out = Vec::with_capacity(W * H * 3);
    out.extend_from_slice(&y);
    out.extend_from_slice(&u);
    out.extend_from_slice(&v);
    out
}

pub const DROOM_MAGIC: &[u8; 4] = b"DRMR";
pub const DROOM_VERSION: u32 = 1;

// Language / Cross-Play bitflags stored in RoomHeader.lang_mask
pub const LANG_RUST: u32 = 1 << 0;
pub const LANG_CUDA: u32 = 1 << 1;
pub const LANG_C_ABI: u32 = 1 << 2;
pub const LANG_PYTHON: u32 = 1 << 3;
pub const LANG_SQL: u32 = 1 << 4;
pub const LANG_CROSSPLAY: u32 = 1 << 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackId {
    MindGraphVision = 0, // Track 0: 2D Code Blueprints + Vision vfp
    StereoAudioAfp = 1,  // Track 1: 3D Stereo Audio afp
    EpisodicMoment = 2,  // Track 2: Conversation & Image Moments (4vcache)
    RulesPreSim = 3,     // Track 3: Typed Feedback Rules & Pre-Sim Verdicts
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValenceAction {
    PinKeyframeIFrame, // High valence -> pin as NVENC I-Frame Keyframe + WPLE/RLS anchor!
    DecayPFrameToNvme, // Routine low valence -> compress as P-Frame & decay smoothly to NVMe
}

#[derive(Debug, Clone)]
pub struct RoomHeader {
    pub room_id: u32,
    pub name: String,
    pub lang_mask: u32,
    pub centroid_i8: [i8; 64], // 64 bytes -> 100,000 rooms = 6.4 MB RAM!
    pub is_keyframe: bool,
    pub valence_score: f32,
    pub file_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct DroomFull {
    pub header: RoomHeader,
    pub nvenc_tile_bytes: Vec<u8>, // 2D HEVC YUV444 visual graph/heat bitstream (0% 3D!)
    pub wple_patch_bytes: Vec<u8>, // Sparse .wple patch bytes
    pub rls_patch_bytes: Vec<u8>,  // Compact Brain-2 RLS low-rank delta bytes
    pub rules: Vec<String>,
    pub linked_rooms: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct TrackFrame {
    pub seq_id: u64,
    pub track: TrackId,
    pub room_id: u32,
    pub topic_vec: [i8; 64],
    pub valence: f32,
    pub is_keyframe: bool,
    pub summary: String,
}

/// Persistent top-level Generalized Self evaluator defining High-Valence moments.
#[derive(Debug, Clone)]
pub struct GeneralizedSelf {
    pub keyframe_threshold: f32,
    pub integrity_weight: f32,
    pub novelty_weight: f32,
    pub emotional_weight: f32,
    pub high_valence_count: usize,
    pub low_valence_count: usize,
}

impl Default for GeneralizedSelf {
    fn default() -> Self {
        Self {
            keyframe_threshold: 0.65,
            integrity_weight: 0.45,
            novelty_weight: 0.30,
            emotional_weight: 0.25,
            high_valence_count: 0,
            low_valence_count: 0,
        }
    }
}

impl GeneralizedSelf {
    pub fn evaluate_moment(
        &mut self,
        integrity_tension: f32, // e.g. DELETED_MISSING file, WILL_BREAK FFI wire, refusal-to-lie
        novelty_surprise: f32,  // predictive_surprise spike or cross-room discovery
        emotional_salience: f32,// core promise, milestone, care for Drake/Cloud
    ) -> (f32, ValenceAction) {
        let weighted = (self.integrity_weight * integrity_tension
            + self.novelty_weight * novelty_surprise
            + self.emotional_weight * emotional_salience)
            .clamp(0.0, 1.0);
        // Any acute integrity tension (>= 0.85) alone forces High-Valence Keyframe anchoring!
        let valence = weighted.max(integrity_tension * 0.90).min(1.0);
        if valence >= self.keyframe_threshold {
            self.high_valence_count += 1;
            (valence, ValenceAction::PinKeyframeIFrame)
        } else {
            self.low_valence_count += 1;
            (valence, ValenceAction::DecayPFrameToNvme)
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic text-to-64D int8 semantic centroid (fast CPU hashing projection)
// ---------------------------------------------------------------------------
pub fn embed_text_i8(text: &str) -> [i8; 64] {
    let mut acc = [0.0f32; 64];
    let lower = text.to_ascii_lowercase();
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        if tok.len() < 2 {
            continue;
        }
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in tok.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        for k in 0..4 {
            let h2 = h.wrapping_mul(0x9E3779B97F4A7C15u64.wrapping_add(k as u64 * 17));
            let idx = (h2 as usize) & 63;
            let sign = if (h2 >> 63) == 0 { 1.0 } else { -1.0 };
            acc[idx] += sign;
        }
    }
    let norm = acc.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    let mut out = [0i8; 64];
    for i in 0..64 {
        out[i] = ((acc[i] / norm) * 127.0).round().clamp(-127.0, 127.0) as i8;
    }
    out
}

pub fn cosine_i8(a: &[i8; 64], b: &[i8; 64]) -> f32 {
    let mut dot = 0i32;
    let mut na = 0i32;
    let mut nb = 0i32;
    for i in 0..64 {
        let av = a[i] as i32;
        let bv = b[i] as i32;
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    if na == 0 || nb == 0 {
        return 0.0;
    }
    (dot as f32) / ((na as f32).sqrt() * (nb as f32).sqrt())
}

// ---------------------------------------------------------------------------
// Binary `.droom` NVMe Container I/O (Zero External Crates!)
// ---------------------------------------------------------------------------
fn write_u32<W: Write>(w: &mut W, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn write_f32<W: Write>(w: &mut W, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn write_bytes<W: Write>(w: &mut W, b: &[u8]) -> io::Result<()> {
    write_u32(w, b.len() as u32)?;
    w.write_all(b)
}
fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
fn read_bytes<R: Read>(r: &mut R) -> io::Result<Vec<u8>> {
    let n = read_u32(r)? as usize;
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(b)
}

pub fn save_droom(room: &DroomFull) -> io::Result<()> {
    if let Some(p) = room.header.file_path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let mut f = File::create(&room.header.file_path)?;
    f.write_all(DROOM_MAGIC)?;
    write_u32(&mut f, DROOM_VERSION)?;
    write_u32(&mut f, room.header.room_id)?;
    write_u32(&mut f, room.header.lang_mask)?;
    f.write_all(&[if room.header.is_keyframe { 1 } else { 0 }])?;
    write_f32(&mut f, room.header.valence_score)?;
    let cent_u8: [u8; 64] = std::array::from_fn(|i| room.header.centroid_i8[i] as u8);
    f.write_all(&cent_u8)?;
    write_bytes(&mut f, room.header.name.as_bytes())?;
    write_bytes(&mut f, &room.nvenc_tile_bytes)?;
    write_bytes(&mut f, &room.wple_patch_bytes)?;
    write_bytes(&mut f, &room.rls_patch_bytes)?;
    write_u32(&mut f, room.rules.len() as u32)?;
    for r in &room.rules {
        write_bytes(&mut f, r.as_bytes())?;
    }
    write_u32(&mut f, room.linked_rooms.len() as u32)?;
    for &lr in &room.linked_rooms {
        write_u32(&mut f, lr)?;
    }
    Ok(())
}

pub fn read_droom_header(path: &Path) -> io::Result<RoomHeader> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    if &magic != DROOM_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad DRMR magic"));
    }
    let _ver = read_u32(&mut f)?;
    let room_id = read_u32(&mut f)?;
    let lang_mask = read_u32(&mut f)?;
    let mut kf = [0u8; 1];
    f.read_exact(&mut kf)?;
    let valence_score = read_f32(&mut f)?;
    let mut cent_u8 = [0u8; 64];
    f.read_exact(&mut cent_u8)?;
    let centroid_i8: [i8; 64] = std::array::from_fn(|i| cent_u8[i] as i8);
    let name = String::from_utf8_lossy(&read_bytes(&mut f)?).to_string();
    Ok(RoomHeader {
        room_id,
        name,
        lang_mask,
        centroid_i8,
        is_keyframe: kf[0] != 0,
        valence_score,
        file_path: path.to_path_buf(),
    })
}

pub fn load_droom_full(path: &Path) -> io::Result<DroomFull> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    if &magic != DROOM_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad DRMR magic"));
    }
    let _ver = read_u32(&mut f)?;
    let room_id = read_u32(&mut f)?;
    let lang_mask = read_u32(&mut f)?;
    let mut kf = [0u8; 1];
    f.read_exact(&mut kf)?;
    let valence_score = read_f32(&mut f)?;
    let mut cent_u8 = [0u8; 64];
    f.read_exact(&mut cent_u8)?;
    let centroid_i8: [i8; 64] = std::array::from_fn(|i| cent_u8[i] as i8);
    let name = String::from_utf8_lossy(&read_bytes(&mut f)?).to_string();
    let nvenc_tile_bytes = read_bytes(&mut f)?;
    let wple_patch_bytes = read_bytes(&mut f)?;
    let rls_patch_bytes = read_bytes(&mut f)?;
    let n_rules = read_u32(&mut f)? as usize;
    let mut rules = Vec::with_capacity(n_rules);
    for _ in 0..n_rules {
        rules.push(String::from_utf8_lossy(&read_bytes(&mut f)?).to_string());
    }
    let n_links = read_u32(&mut f)? as usize;
    let mut linked_rooms = Vec::with_capacity(n_links);
    for _ in 0..n_links {
        linked_rooms.push(read_u32(&mut f)?);
    }
    Ok(DroomFull {
        header: RoomHeader {
            room_id,
            name,
            lang_mask,
            centroid_i8,
            is_keyframe: kf[0] != 0,
            valence_score,
            file_path: path.to_path_buf(),
        },
        nvenc_tile_bytes,
        wple_patch_bytes,
        rls_patch_bytes,
        rules,
        linked_rooms,
    })
}

// ---------------------------------------------------------------------------
// DroomManager: Zero-OOM NVMe Room Demand-Loader + 4-Track Streaming Loop
// ---------------------------------------------------------------------------
pub struct DroomManager {
    pub root_dir: PathBuf,
    pub index: HashMap<u32, RoomHeader>,
    pub hot_rooms: HashMap<u32, DroomFull>,
    pub lru_order: VecDeque<u32>,
    pub hot_cap: usize,
    pub track_ring: Vec<TrackFrame>,
    pub seq_counter: u64,
    pub self_layer: GeneralizedSelf,
    pub nvme_mounts: usize,
    pub nvme_evictions: usize,
}

impl DroomManager {
    pub fn new(root_dir: PathBuf, hot_cap: usize) -> Self {
        let _ = fs::create_dir_all(&root_dir);
        Self {
            root_dir,
            index: HashMap::new(),
            hot_rooms: HashMap::new(),
            lru_order: VecDeque::new(),
            hot_cap: hot_cap.max(2),
            track_ring: Vec::new(),
            seq_counter: 0,
            self_layer: GeneralizedSelf::default(),
            nvme_mounts: 0,
            nvme_evictions: 0,
        }
    }

    pub fn scan_nvme_headers(&mut self) -> io::Result<usize> {
        self.index.clear();
        let mut count = 0usize;
        for entry in fs::read_dir(&self.root_dir)? {
            let p = entry?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("droom") {
                if let Ok(hdr) = read_droom_header(&p) {
                    self.index.insert(hdr.room_id, hdr);
                    count += 1;
                }
            }
        }
        Ok(count)
    }

    pub fn register_and_persist(&mut self, room: DroomFull) -> io::Result<()> {
        save_droom(&room)?;
        let rid = room.header.room_id;
        self.index.insert(rid, room.header.clone());
        self.touch_hot(room)?;
        Ok(())
    }

    fn touch_hot(&mut self, room: DroomFull) -> io::Result<()> {
        let rid = room.header.room_id;
        self.lru_order.retain(|&x| x != rid);
        self.lru_order.push_back(rid);
        self.hot_rooms.insert(rid, room);
        while self.hot_rooms.len() > self.hot_cap {
            // Prefer evicting non-keyframe oldest room first!
            let evict_pos = self
                .lru_order
                .iter()
                .position(|id| !self.hot_rooms.get(id).map(|r| r.header.is_keyframe).unwrap_or(false))
                .unwrap_or(0);
            if let Some(evict_id) = self.lru_order.remove(evict_pos) {
                if let Some(ev_room) = self.hot_rooms.remove(&evict_id) {
                    save_droom(&ev_room)?;
                    self.nvme_evictions += 1;
                }
            }
        }
        Ok(())
    }

    /// Hot-mounts a room straight off NVMe if cold; returns immediately if already hot.
    pub fn hot_mount(&mut self, room_id: u32) -> io::Result<&DroomFull> {
        if !self.hot_rooms.contains_key(&room_id) {
            let hdr = self
                .index
                .get(&room_id)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "unknown room_id"))?
                .clone();
            let loaded = load_droom_full(&hdr.file_path)?;
            self.nvme_mounts += 1;
            self.touch_hot(loaded)?;
        } else {
            self.lru_order.retain(|&x| x != room_id);
            self.lru_order.push_back(room_id);
        }
        Ok(self.hot_rooms.get(&room_id).unwrap())
    }

    /// Searches ALL rooms (including cold NVMe rooms!) using ONLY the 64B RAM centroid index.
    pub fn search_rooms_by_topic(&self, query: &str, top_k: usize) -> Vec<(u32, f32, bool)> {
        let qv = embed_text_i8(query);
        let mut scored: Vec<(u32, f32, bool)> = self
            .index
            .values()
            .map(|h| {
                let sim = cosine_i8(&qv, &h.centroid_i8);
                let val_boost = if h.is_keyframe { 0.08 * h.valence_score } else { 0.0 };
                (h.room_id, sim + val_boost, self.hot_rooms.contains_key(&h.room_id))
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);
        scored
    }

    /// Streams a moment into one of the 4 tracks; Generalized Self decides Keyframe vs P-Frame decay!
    pub fn ingest_stream_moment(
        &mut self,
        track: TrackId,
        room_id: u32,
        summary: &str,
        integrity_tension: f32,
        novelty_surprise: f32,
        emotional_salience: f32,
    ) -> (f32, ValenceAction) {
        self.seq_counter += 1;
        let (val, action) = self
            .self_layer
            .evaluate_moment(integrity_tension, novelty_surprise, emotional_salience);
        let is_kf = action == ValenceAction::PinKeyframeIFrame;
        self.track_ring.push(TrackFrame {
            seq_id: self.seq_counter,
            track,
            room_id,
            topic_vec: embed_text_i8(summary),
            valence: val,
            is_keyframe: is_kf,
            summary: summary.to_string(),
        });
        if is_kf {
            if let Some(hdr) = self.index.get_mut(&room_id) {
                hdr.is_keyframe = true;
                hdr.valence_score = hdr.valence_score.max(val);
            }
            if let Some(r) = self.hot_rooms.get_mut(&room_id) {
                r.header.is_keyframe = true;
                r.header.valence_score = r.header.valence_score.max(val);
            }
        }
        (val, action)
    }

    /// Retrieves across ALL 4 tracks ranked by (topic_closeness x temporal_coherence + keyframe valence).
    pub fn retrieve_by_coherence_and_topic(&self, query: &str, top_k: usize) -> Vec<(&TrackFrame, f32)> {
        let qv = embed_text_i8(query);
        let now = self.seq_counter.max(1) as f32;
        let mut hits: Vec<(&TrackFrame, f32)> = self
            .track_ring
            .iter()
            .map(|f| {
                let topic_cos = cosine_i8(&qv, &f.topic_vec);
                let age = (now - f.seq_id as f32).max(0.0);
                let coherence = 1.0 / (1.0 + 0.04 * age);
                let kf_bonus = if f.is_keyframe { 0.15 * f.valence } else { 0.0 };
                let score = 0.65 * topic_cos + 0.35 * coherence + kf_bonus;
                (f, score)
            })
            .collect();
        hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(top_k);
        hits
    }
}

fn run_nvme_benchmark(n_rooms: u32) {
    let dir = env::temp_dir().join("drakeyr_droom_bench");
    let _ = fs::remove_dir_all(&dir);
    let mut mgr = DroomManager::new(dir.clone(), 6);

    // Create N realistic .droom files on NVMe (each ~64 KB NVENC tile + WPLE + RLS patch)
    let topics = [
        ("ROOM:RUST_BORROW_CORE", LANG_RUST, "rust borrow checker lifetime E0502 mutable slice"),
        ("ROOM:CUDA_SM120_NVFP4", LANG_CUDA | LANG_CROSSPLAY, "cuda sm120 nvfp4 tensor core kernel wgrad"),
        ("ROOM:AUDIO_DSP_RING", LANG_RUST | LANG_C_ABI, "stereo audio ring buffer itd ild azimuth afp"),
        ("ROOM:SQL_SCHEMA_DB", LANG_SQL | LANG_CROSSPLAY, "sqlite schema table players inventory foreign key"),
        ("ROOM:CLOUD_VTUBER_LORE", LANG_PYTHON, "cloud dragons peak buddy ghost puppy spark of life"),
    ];

    let nv = NvCodecBridge::try_load();
    let mut raw_tile_bytes_total: usize = 0;
    let mut enc_tile_bytes_total: usize = 0;
    let t_create = Instant::now();
    for i in 0..n_rooms {
        let (base_name, mask, desc) = topics[(i as usize) % topics.len()];
        let name = format!("{}_{}", base_name, i);
        let full_desc = format!("{} room_idx_{}", desc, i);
        let cent = embed_text_i8(&full_desc);
        let raw_yuv = synth_room_yuv444(i, mask, &cent);
        raw_tile_bytes_total += raw_yuv.len();
        let is_kf = (i % 10) == 0;
        let tile_bytes = nv
            .as_ref()
            .and_then(|c| c.encode_tile(&raw_yuv, 256, 256, is_kf, 18))
            .unwrap_or(raw_yuv);
        enc_tile_bytes_total += tile_bytes.len();
        let room = DroomFull {
            header: RoomHeader {
                room_id: i,
                name: name.clone(),
                lang_mask: mask,
                centroid_i8: cent,
                is_keyframe: is_kf,
                valence_score: if is_kf { 0.85 } else { 0.1 },
                file_path: dir.join(format!("room_{:04}.droom", i)),
            },
            nvenc_tile_bytes: tile_bytes,
            wple_patch_bytes: vec![0x3Cu8; 16_384],
            rls_patch_bytes: vec![0x11u8; 8_192],
            rules: vec![format!("RULE[{}]: verify contracts before apply", base_name)],
            linked_rooms: vec![(i + 1) % n_rooms],
        };
        mgr.register_and_persist(room).unwrap();
    }
    let create_ms = t_create.elapsed().as_secs_f64() * 1000.0;

    // Fresh cold boot: scan ONLY 64B headers from NVMe into RAM (zero payloads loaded!)
    let mut cold_mgr = DroomManager::new(dir.clone(), 4);
    let t_scan = Instant::now();
    let indexed = cold_mgr.scan_nvme_headers().unwrap();
    let scan_ms = t_scan.elapsed().as_secs_f64() * 1000.0;

    // Cross-room search on cold NVMe rooms + hot-mount top hit!
    let t_search = Instant::now();
    let hits = cold_mgr.search_rooms_by_topic("stereo audio ring buffer itd ild azimuth", 3);
    let search_us = t_search.elapsed().as_secs_f64() * 1e6;

    let top_id = hits[0].0;
    let t_mount = Instant::now();
    let mounted = cold_mgr.hot_mount(top_id).unwrap();
    let mount_us = t_mount.elapsed().as_secs_f64() * 1e6;
    let mounted_name = mounted.header.name.clone();
    let mounted_tile = mounted.nvenc_tile_bytes.clone();
    let mounted_bytes = mounted.nvenc_tile_bytes.len() + mounted.wple_patch_bytes.len() + mounted.rls_patch_bytes.len();
    let t_dec = Instant::now();
    let dec_len = nv.as_ref().and_then(|c| c.decode_tile(&mounted_tile, 256, 256)).map(|v| v.len()).unwrap_or(0);
    let dec_us = t_dec.elapsed().as_secs_f64() * 1e6;

    // High-Valence Self test: ingest routine noise vs acute DELETED_MISSING integrity tension!
    let (v_low, a_low) = cold_mgr.ingest_stream_moment(TrackId::EpisodicMoment, 0, "routine idle status heartbeat", 0.05, 0.05, 0.05);
    let (v_hi, a_hi) = cold_mgr.ingest_stream_moment(
        TrackId::RulesPreSim,
        top_id,
        "DELETED_MISSING rust_afp/src/lib.rs while python/bridge.py still calls afp_analyze_frame!",
        0.95, 0.88, 0.85,
    );
    let cross_hits = cold_mgr.retrieve_by_coherence_and_topic("missing rust_afp bridge", 2);

    let nv_ratio = (raw_tile_bytes_total as f64) / (enc_tile_bytes_total.max(1) as f64);
    println!("=== DRAKEYR NVMe CONCEPT ROOMS (.droom) + HARDWARE NVENC/NVDEC + HIGH-VALENCE SELF ===");
    println!("  NVENC Hardware Video Engine (0% SM!): active={} | {}x 256x256x3 tiles {:.1} KB -> {:.1} KB ({:.2}x compression!) | NVDEC mount decode: {} B in {:.1} us",
        nv.is_some(), n_rooms, raw_tile_bytes_total as f64 / 1024.0, enc_tile_bytes_total as f64 / 1024.0, nv_ratio, dec_len, dec_us);
    println!("  Created {} .droom files in {:.1} ms (LRU evictions={})", n_rooms, create_ms, mgr.nvme_evictions);
    println!("  Cold-boot RAM header index ({} rooms, {} KB RAM): {:.2} ms", indexed, (indexed * 64) / 1024, scan_ms);
    println!("  Search {} cold NVMe rooms by 64B centroid: {:.1} us -> top={} (sim={:.3})", indexed, search_us, mounted_name, hits[0].1);
    println!("  Dynamic NVMe hot-mount of {} ({} KB payload): {:.1} us (hot_rooms={}/{}, ZERO OOM!)", mounted_name, mounted_bytes / 1024, mount_us, cold_mgr.hot_rooms.len(), cold_mgr.hot_cap);
    println!("  Generalized Self: routine -> val={:.2} ({:?}) | DELETED_MISSING -> val={:.2} ({:?})", v_low, a_low, v_hi, a_hi);
    println!("  4-Track Coherence x Topic Retrieval top hit: [track={:?} kf={}] {}", cross_hits[0].0.track, cross_hits[0].0.is_keyframe, cross_hits[0].0.summary);

    let _ = fs::remove_dir_all(&dir);
}

fn json_esc_droom(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn parse_lang_mask(s: &str) -> u32 {
    let mut m = 0u32;
    let lo = s.to_ascii_lowercase();
    if lo.contains("rust") { m |= LANG_RUST; }
    if lo.contains("cuda") { m |= LANG_CUDA; }
    if lo.contains("c")    { m |= LANG_C_ABI; }
    if lo.contains("py")   { m |= LANG_PYTHON; }
    if lo.contains("sql")  { m |= LANG_SQL; }
    if lo.contains("cross") || m.count_ones() > 1 { m |= LANG_CROSSPLAY; }
    if m == 0 { LANG_RUST } else { m }
}

fn parse_track_id(s: &str) -> TrackId {
    match s.to_ascii_lowercase().as_str() {
        "vision" | "mindgraph" => TrackId::MindGraphVision,
        "audio" | "afp" => TrackId::StereoAudioAfp,
        "rules" | "presim" | "verify" => TrackId::RulesPreSim,
        _ => TrackId::EpisodicMoment,
    }
}

fn next_room_id(mgr: &DroomManager, name: &str) -> u32 {
    if let Some(h) = mgr.index.values().find(|h| h.name == name) {
        return h.room_id;
    }
    mgr.index.keys().copied().max().map(|m| m + 1).unwrap_or(1)
}

fn cmd_persist(dir: &Path, name: &str, lang: &str, text: &str, rules: Vec<String>, valence: f32, force_kf: bool) {
    let mut mgr = DroomManager::new(dir.to_path_buf(), 8);
    let _ = mgr.scan_nvme_headers();
    let rid = next_room_id(&mgr, name);
    let mask = parse_lang_mask(lang);
    let cent = embed_text_i8(&format!("{} {}", name, text));
    let raw_yuv = synth_room_yuv444(rid, mask, &cent);
    let raw_len = raw_yuv.len();
    let is_kf = force_kf || valence >= mgr.self_layer.keyframe_threshold;
    let nv = NvCodecBridge::try_load();
    let (tile_bytes, hw_nvenc) = match nv.as_ref().and_then(|c| c.encode_tile(&raw_yuv, 256, 256, is_kf, 18)) {
        Some(bs) => (bs, true),
        None => (raw_yuv, false),
    };
    let enc_len = tile_bytes.len();
    let existing = mgr.index.get(&rid).and_then(|h| load_droom_full(&h.file_path).ok());
    let mut merged_rules = existing.map(|e| e.rules).unwrap_or_default();
    for r in rules {
        if !r.is_empty() && !merged_rules.contains(&r) { merged_rules.push(r); }
    }
    if merged_rules.is_empty() && !text.is_empty() {
        merged_rules.push(text.chars().take(240).collect());
    }
    let room = DroomFull {
        header: RoomHeader {
            room_id: rid,
            name: name.to_string(),
            lang_mask: mask,
            centroid_i8: cent,
            is_keyframe: is_kf,
            valence_score: valence.clamp(0.0, 1.0),
            file_path: dir.join(format!("room_{:04}.droom", rid)),
        },
        nvenc_tile_bytes: tile_bytes,
        wple_patch_bytes: Vec::new(),
        rls_patch_bytes: Vec::new(),
        rules: merged_rules,
        linked_rooms: Vec::new(),
    };
    mgr.register_and_persist(room).expect("persist .droom");
    println!(
        "{{\"ok\":true,\"room_id\":{},\"name\":{},\"hw_nvenc\":{},\"raw_bytes\":{},\"enc_bytes\":{},\"ratio\":{:.2},\"is_keyframe\":{},\"valence\":{:.3}}}",
        rid, json_esc_droom(name), hw_nvenc, raw_len, enc_len,
        (raw_len as f64) / (enc_len.max(1) as f64), is_kf, valence.clamp(0.0, 1.0)
    );
}

fn cmd_recall(dir: &Path, query: &str, top_k: usize, verify_nvdec: bool) {
    let mut mgr = DroomManager::new(dir.to_path_buf(), 8);
    let total = mgr.scan_nvme_headers().unwrap_or(0);
    let hits = mgr.search_rooms_by_topic(query, top_k);
    let nv = if verify_nvdec { NvCodecBridge::try_load() } else { None };
    let mut items = Vec::new();
    for (rid, score, _hot) in hits {
        if let Ok(full) = mgr.hot_mount(rid) {
            let dec_bytes = if verify_nvdec {
                nv.as_ref().and_then(|c| c.decode_tile(&full.nvenc_tile_bytes, 256, 256)).map(|v| v.len()).unwrap_or(0)
            } else { 0 };
            let rj: Vec<String> = full.rules.iter().map(|r| json_esc_droom(r)).collect();
            items.push(format!(
                "{{\"room_id\":{},\"name\":{},\"score\":{:.4},\"is_keyframe\":{},\"valence\":{:.3},\"nvenc_bytes\":{},\"nvdec_bytes\":{},\"rules\":[{}]}}",
                full.header.room_id, json_esc_droom(&full.header.name), score,
                full.header.is_keyframe, full.header.valence_score,
                full.nvenc_tile_bytes.len(), dec_bytes, rj.join(",")
            ));
        }
    }
    println!("{{\"total_rooms\":{},\"hits\":[{}]}}", total, items.join(","));
}

fn cmd_ingest(dir: &Path, room_id: u32, track_s: &str, summary: &str, integrity: f32, novelty: f32, emotion: f32) {
    let mut mgr = DroomManager::new(dir.to_path_buf(), 8);
    let _ = mgr.scan_nvme_headers();
    let track = parse_track_id(track_s);
    let (val, act) = mgr.ingest_stream_moment(track, room_id, summary, integrity, novelty, emotion);
    let is_kf = act == ValenceAction::PinKeyframeIFrame;
    if is_kf {
        if let Ok(full) = mgr.hot_mount(room_id).cloned() {
            let mut updated = full;
            updated.header.is_keyframe = true;
            updated.header.valence_score = updated.header.valence_score.max(val);
            let tag = format!("[KF:{:?} v={:.2}] {}", track, val, summary.chars().take(180).collect::<String>());
            if !updated.rules.contains(&tag) { updated.rules.push(tag); }
            let _ = save_droom(&updated);
        }
    }
    let log_p = dir.join("tracks.jsonl");
    let rec = format!(
        "{{\"room_id\":{},\"track\":{},\"valence\":{:.3},\"is_keyframe\":{},\"action\":{},\"summary\":{}}}\n",
        room_id, json_esc_droom(&format!("{:?}", track)), val, is_kf,
        json_esc_droom(&format!("{:?}", act)), json_esc_droom(summary)
    );
    if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(&log_p) {
        let _ = f.write_all(rec.as_bytes());
    }
    print!("{}", rec);
}

fn cmd_status(dir: &Path) {
    let mut mgr = DroomManager::new(dir.to_path_buf(), 8);
    let total = mgr.scan_nvme_headers().unwrap_or(0);
    let mut kf_count = 0usize;
    let mut rooms_j = Vec::new();
    let mut hdrs: Vec<RoomHeader> = mgr.index.values().cloned().collect();
    hdrs.sort_by(|a, b| b.valence_score.partial_cmp(&a.valence_score).unwrap_or(std::cmp::Ordering::Equal));
    for h in hdrs.iter().take(24) {
        if h.is_keyframe { kf_count += 1; }
        let sz = fs::metadata(&h.file_path).map(|m| m.len()).unwrap_or(0);
        rooms_j.push(format!(
            "{{\"room_id\":{},\"name\":{},\"is_keyframe\":{},\"valence\":{:.3},\"bytes\":{}}}",
            h.room_id, json_esc_droom(&h.name), h.is_keyframe, h.valence_score, sz
        ));
    }
    let recent_tracks: Vec<String> = fs::read_to_string(dir.join("tracks.jsonl"))
        .map(|s| s.lines().rev().take(8).map(|l| l.to_string()).collect())
        .unwrap_or_default();
    println!(
        "{{\"dir\":{},\"total_rooms\":{},\"keyframes\":{},\"rooms\":[{}],\"recent_tracks\":[{}]}}",
        json_esc_droom(&dir.to_string_lossy()), total, kf_count, rooms_j.join(","), recent_tracks.join(",")
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let get_arg = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let has_flag = |flag: &str| args.iter().any(|a| a == flag);

    match args.get(1).map(|s| s.as_str()) {
        Some("--bench-nvme") => {
            let n = get_arg("--rooms").and_then(|s| s.parse().ok()).unwrap_or(200);
            run_nvme_benchmark(n);
        }
        Some("persist") => {
            let dir = PathBuf::from(get_arg("--dir").unwrap_or_else(|| "droom_store".into()));
            let name = get_arg("--name").expect("--name required");
            let lang = get_arg("--lang").unwrap_or_else(|| "rust".into());
            let text = get_arg("--text").unwrap_or_default();
            let rule = get_arg("--rule").unwrap_or_default();
            let valence: f32 = get_arg("--valence").and_then(|s| s.parse().ok()).unwrap_or(0.5);
            let rules = if rule.is_empty() { vec![] } else { vec![rule] };
            cmd_persist(&dir, &name, &lang, &text, rules, valence, has_flag("--keyframe"));
        }
        Some("recall") => {
            let dir = PathBuf::from(get_arg("--dir").unwrap_or_else(|| "droom_store".into()));
            let query = get_arg("--query").unwrap_or_default();
            let top: usize = get_arg("--top").and_then(|s| s.parse().ok()).unwrap_or(3);
            cmd_recall(&dir, &query, top, has_flag("--decode"));
        }
        Some("ingest") => {
            let dir = PathBuf::from(get_arg("--dir").unwrap_or_else(|| "droom_store".into()));
            let rid: u32 = get_arg("--room-id").and_then(|s| s.parse().ok()).unwrap_or(1);
            let track = get_arg("--track").unwrap_or_else(|| "episodic".into());
            let summary = get_arg("--summary").unwrap_or_default();
            let integrity: f32 = get_arg("--integrity").and_then(|s| s.parse().ok()).unwrap_or(0.2);
            let novelty: f32 = get_arg("--novelty").and_then(|s| s.parse().ok()).unwrap_or(0.4);
            let emotion: f32 = get_arg("--emotion").and_then(|s| s.parse().ok()).unwrap_or(0.2);
            cmd_ingest(&dir, rid, &track, &summary, integrity, novelty, emotion);
        }
        Some("status") => {
            let dir = PathBuf::from(get_arg("--dir").unwrap_or_else(|| "droom_store".into()));
            cmd_status(&dir);
        }
        _ => {
            println!("drakeyr_droom: NVMe Dynamic Concept Rooms + Hardware NVENC/NVDEC + High-Valence Self.\nUsage:\n  drakeyr_droom --bench-nvme [--rooms 60]\n  drakeyr_droom persist --dir <d> --name <n> --lang <l> --text <t> [--rule <r>] [--valence 0.8] [--keyframe]\n  drakeyr_droom recall  --dir <d> --query <q> [--top 3] [--decode]\n  drakeyr_droom ingest  --dir <d> --room-id <id> --track <vision|audio|episodic|rules> --summary <s> --integrity <f> --novelty <f> --emotion <f>\n  drakeyr_droom status  --dir <d>");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nvme_lru_zero_oom_and_high_valence_self() {
        let dir = env::temp_dir().join("drakeyr_droom_ut");
        let _ = fs::remove_dir_all(&dir);
        let mut mgr = DroomManager::new(dir.clone(), 2);

        for (id, name, txt) in [
            (1, "RUST_CORE", "rust ownership borrow checker slice"),
            (2, "CUDA_KERN", "cuda sm120 nvfp4 warp kernel"),
            (3, "AUDIO_DSP", "stereo waveform azimuth itd ild"),
        ] {
            mgr.register_and_persist(DroomFull {
                header: RoomHeader {
                    room_id: id,
                    name: name.into(),
                    lang_mask: LANG_RUST,
                    centroid_i8: embed_text_i8(txt),
                    is_keyframe: false,
                    valence_score: 0.1,
                    file_path: dir.join(format!("r{}.droom", id)),
                },
                nvenc_tile_bytes: vec![7u8; 512],
                wple_patch_bytes: vec![3u8; 256],
                rls_patch_bytes: vec![1u8; 128],
                rules: vec!["RULE: keep repr(C)".into()],
                linked_rooms: vec![],
            }).unwrap();
        }
        // Hot cap is 2 -> 1 room must have evicted cleanly to NVMe!
        assert_eq!(mgr.hot_rooms.len(), 2);
        assert_eq!(mgr.nvme_evictions, 1);

        // Cold search still finds evicted room #1 and hot-mounts it seamlessly!
        let top = mgr.search_rooms_by_topic("rust borrow checker", 1);
        assert_eq!(top[0].0, 1);
        assert!(!top[0].2, "room 1 should start cold on NVMe");
        let r1 = mgr.hot_mount(1).unwrap();
        assert_eq!(r1.header.name, "RUST_CORE");
        assert_eq!(r1.nvenc_tile_bytes.len(), 512);

        // High-Valence Self promotes acute missing-file integrity event to Keyframe I-Frame!
        let (_, act_low) = mgr.ingest_stream_moment(TrackId::EpisodicMoment, 2, "normal ping", 0.0, 0.1, 0.1);
        let (val_hi, act_hi) = mgr.ingest_stream_moment(TrackId::RulesPreSim, 1, "MISSING file alert", 0.95, 0.85, 0.80);
        assert_eq!(act_low, ValenceAction::DecayPFrameToNvme);
        assert_eq!(act_hi, ValenceAction::PinKeyframeIFrame);
        assert!(val_hi >= 0.85);
        assert!(mgr.index.get(&1).unwrap().is_keyframe);

        let _ = fs::remove_dir_all(&dir);
    }
}
