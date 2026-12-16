//! Specialized Variant: Hybrid Causal + Block-4 Pseudo-Diffusion Ouro Looped Transformer
//! Powered directly by drakeyr_sm120_v2.lib (RMSNorm, Vec8 SwiGLU, BitSplit 8-bit AdamW).
//! Self-contained, zero external downloads — builds a clean procedural reasoning benchmark
//! and runs Original Causal Ouro (Model A) vs Hybrid Block-4 Anti-Stutter Pseudo-Diffusion (Model B).
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::time::Instant;

const V_MAX: usize = 2048;
const DOC: u16 = 256;
const USER: u16 = 257;
const ANSWER: u16 = 258;
const END: u16 = 259;
const MASK_TOK: u16 = 261;

const D: usize = 256;
const H: usize = 4;
const DH: usize = 64;
const FFN: usize = 768;
const K_LOOPS: usize = 3; // 1 Prelude + 2 Recurrent * 3 + 1 Coda = 8 effective layers
const BLK: usize = 4;
const L_SEQ: usize = 104;
const H2D: i32 = 1;
const D2H: i32 = 2;
const D2D: i32 = 3;

#[link(name = "cudart")]
extern "C" {
    fn cudaMalloc(p: *mut *mut c_void, sz: usize) -> i32;
    fn cudaFree(p: *mut c_void) -> i32;
    fn cudaMemset(p: *mut c_void, val: i32, sz: usize) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, sz: usize, kind: i32) -> i32;
    fn cudaDeviceSynchronize() -> i32;
}
#[link(name = "drakeyr_sm120_v2")]
extern "C" {
    fn drakeyr_v2_rmsnorm_fwd(x: *const c_void, w: *const f32, out: *mut c_void, rstd: *mut f32, n: i32, d: i32, eps: f32, s: *mut c_void) -> i32;
    fn drakeyr_v2_rmsnorm_bwd(x: *const c_void, w: *const f32, rstd: *const f32, dout: *const c_void, dx: *mut c_void, dw: *mut f32, n: i32, d: i32, s: *mut c_void) -> i32;
    fn drakeyr_v2_swiglu_fwd(g: *const c_void, u: *const c_void, out: *mut c_void, n: i64, s: *mut c_void) -> i32;
    fn drakeyr_v2_swiglu_bwd(g: *const c_void, u: *const c_void, dout: *const c_void, dg: *mut c_void, du: *mut c_void, n: i64, s: *mut c_void) -> i32;
    fn drakeyr_v2_adamw_bitsplit_8bit(w: *mut c_void, r: *mut i16, g: *const c_void, mq: *mut i8, vq: *mut u8, ms: *mut f32, vs: *mut f32, n: i64, lr: f32, wd: f32, b1: f32, b2: f32, ib1: f32, ib2: f32, eps: f32, gs: f32, s: *mut c_void) -> i32;
}
#[link(name = "gpu_ab")]
extern "C" {
    fn ab_init();
    fn ab_gemm(ta: i32, tb: i32, m: i32, n: i32, k: i32, a: *const c_void, lda: i32, b: *const c_void, ldb: i32, c: *mut c_void, ldc: i32, beta: f32);
    fn ab_embed_fwd(ids: *const u16, w: *const c_void, out: *mut c_void, n: i32, d: i32);
    fn ab_embed_bwd(ids: *const u16, dy: *const c_void, dw: *mut f32, n: i32, d: i32);
    fn ab_f32_to_bf16(src: *const f32, dst: *mut c_void, n: i64);
    fn ab_add_bf16(a: *mut c_void, b: *const c_void, n: i64);
    fn ab_scale_add_bf16(dst: *mut c_void, a: *const c_void, sa: f32, b: *const c_void, sb: f32, n: i64);
    fn ab_adamw_f32(w: *mut f32, g: *const f32, m: *mut f32, v: *mut f32, n: i64, lr: f32, wd: f32, b1: f32, b2: f32, ib1: f32, ib2: f32);
    fn ab_rope(x: *mut c_void, b: i32, t: i32, l: i32, h: i32, dh: i32, mode: i32, sign: i32);
    fn ab_attn_fwd(q: *const c_void, k: *const c_void, v: *const c_void, o: *mut c_void, lse: *mut f32, b: i32, t: i32, l: i32, h: i32, dh: i32, blk: i32, mode: i32);
    fn ab_attn_bwd(q: *const c_void, k: *const c_void, v: *const c_void, o: *const c_void, do_: *const c_void, lse: *const f32, dq: *mut c_void, dk: *mut f32, dv: *mut f32, b: i32, t: i32, l: i32, h: i32, dh: i32, blk: i32, mode: i32);
    fn ab_masked_ce(logits: *mut c_void, targets: *const i32, losses: *mut f32, n: i32, v: i32, inv_active: f32);
}

#[inline] fn f32_to_bf16(x: f32) -> u16 { ((x.to_bits().wrapping_add(0x7FFF + ((x.to_bits() >> 16) & 1))) >> 16) as u16 }
#[inline] fn bf16_to_f32(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

fn d_alloc(bytes: usize) -> *mut c_void {
    let mut p = null_mut();
    assert_eq!(unsafe { cudaMalloc(&mut p, bytes.max(16)) }, 0);
    unsafe { cudaMemset(p, 0, bytes.max(16)); }
    p
}
fn h2d<T>(dst: *mut c_void, src: &[T]) { assert_eq!(unsafe { cudaMemcpy(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), H2D) }, 0); }
fn d2h<T>(dst: &mut [T], src: *const c_void) { assert_eq!(unsafe { cudaMemcpy(dst.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(dst), D2H) }, 0); }
fn d2d(dst: *mut c_void, src: *const c_void, bytes: usize) { assert_eq!(unsafe { cudaMemcpy(dst, src, bytes, D2D) }, 0); }
fn d_zero(p: *mut c_void, bytes: usize) { assert_eq!(unsafe { cudaMemset(p, 0, bytes) }, 0); }
fn sync() { assert_eq!(unsafe { cudaDeviceSynchronize() }, 0); }

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn f32(&mut self) -> f32 { ((self.next_u64() >> 40) as f32) / 16777216.0 }
    fn normal(&mut self, std: f32) -> f32 {
        let u1 = self.f32().max(1e-7);
        let u2 = self.f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * std
    }
}

// Self-contained word+byte vocabulary (zero external files!)
fn segments(s: &[u8], mut f: impl FnMut(&[u8])) {
    let mut pos = 0;
    while pos < s.len() {
        let begin = pos;
        if s[pos] == b' ' && s.get(pos + 1).is_some_and(|x| x.is_ascii_alphabetic()) { pos += 1; }
        let c = s[pos];
        pos += 1;
        if c.is_ascii_alphabetic() {
            while pos < s.len() && s[pos].is_ascii_alphabetic() { pos += 1; }
        }
        f(&s[begin..pos]);
    }
}

struct Vocab { rows: Vec<Vec<u8>>, ids: HashMap<Vec<u8>, u16> }
impl Vocab {
    fn build_from(corpus: &[String]) -> Self {
        let mut counts: HashMap<Vec<u8>, u32> = HashMap::new();
        for s in corpus {
            segments(s.as_bytes(), |p| if p.len() >= 2 { *counts.entry(p.to_vec()).or_default() += 1; });
        }
        let mut items: Vec<_> = counts.into_iter().collect();
        items.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut rows: Vec<Vec<u8>> = (0..264).map(|i| if i < 256 { vec![i as u8] } else { Vec::new() }).collect();
        let mut ids = HashMap::new();
        for (tok, _) in items.into_iter().take(V_MAX - 264) {
            let id = rows.len() as u16;
            ids.insert(tok.clone(), id);
            rows.push(tok);
        }
        while rows.len() < V_MAX { rows.push(Vec::new()); }
        Self { rows, ids }
    }
    fn encode(&self, s: &str, dest: &mut Vec<u16>) {
        segments(s.as_bytes(), |w| {
            if let Some(&id) = self.ids.get(w) { dest.push(id); }
            else { for &b in w { dest.push(b as u16); } }
        });
    }
    fn decode(&self, toks: &[u16]) -> String {
        let mut bytes = Vec::new();
        for &t in toks { if (t as usize) < self.rows.len() { bytes.extend_from_slice(&self.rows[t as usize]); } }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}

struct Bf16Param { n: usize, w: *mut c_void, res: *mut c_void, g: *mut c_void, mq: *mut c_void, vq: *mut c_void, ms: *mut c_void, vs: *mut c_void }
impl Bf16Param {
    fn new(n: usize, std: f32, rng: &mut Rng) -> Self {
        let nb = (n + 255) >> 8;
        let host: Vec<u16> = (0..n).map(|_| f32_to_bf16(rng.normal(std))).collect();
        let w = d_alloc(n * 2); h2d(w, &host);
        Self { n, w, res: d_alloc(n * 2), g: d_alloc(n * 2), mq: d_alloc(n), vq: d_alloc(n), ms: d_alloc(nb * 4), vs: d_alloc(nb * 4) }
    }
    fn zero_grad(&self) { d_zero(self.g, self.n * 2); }
    fn step(&self, lr: f32, wd: f32, ib1: f32, ib2: f32) {
        assert_eq!(unsafe {
            drakeyr_v2_adamw_bitsplit_8bit(self.w, self.res as *mut i16, self.g, self.mq as *mut i8, self.vq as *mut u8,
                self.ms as *mut f32, self.vs as *mut f32, self.n as i64, lr, wd, 0.9, 0.95, ib1, ib2, 1e-8, 1.0, null_mut())
        }, 0);
    }
}
impl Drop for Bf16Param {
    fn drop(&mut self) { unsafe { cudaFree(self.w); cudaFree(self.res); cudaFree(self.g); cudaFree(self.mq); cudaFree(self.vq); cudaFree(self.ms); cudaFree(self.vs); } }
}

struct F32Param { n: usize, w: *mut c_void, g: *mut c_void, m: *mut c_void, v: *mut c_void }
impl F32Param {
    fn ones(n: usize) -> Self {
        let host = vec![1.0f32; n];
        let w = d_alloc(n * 4); h2d(w, &host);
        Self { n, w, g: d_alloc(n * 4), m: d_alloc(n * 4), v: d_alloc(n * 4) }
    }
    fn zero_grad(&self) { d_zero(self.g, self.n * 4); }
    fn step(&self, lr: f32, ib1: f32, ib2: f32) {
        unsafe { ab_adamw_f32(self.w as *mut f32, self.g as *const f32, self.m as *mut f32, self.v as *mut f32, self.n as i64, lr, 0.0, 0.9, 0.95, ib1, ib2); }
    }
}
impl Drop for F32Param {
    fn drop(&mut self) { unsafe { cudaFree(self.w); cudaFree(self.g); cudaFree(self.m); cudaFree(self.v); } }
}

struct BlockW { n1: F32Param, wq: Bf16Param, wk: Bf16Param, wv: Bf16Param, wo: Bf16Param, n2: F32Param, wg: Bf16Param, wu: Bf16Param, wd: Bf16Param }
impl BlockW {
    fn new(rng: &mut Rng) -> Self {
        let s = (1.0 / (D as f32)).sqrt();
        let s_out = s / (8.0f32).sqrt();
        Self {
            n1: F32Param::ones(D), wq: Bf16Param::new(D * D, s, rng), wk: Bf16Param::new(D * D, s, rng),
            wv: Bf16Param::new(D * D, s, rng), wo: Bf16Param::new(D * D, s_out, rng),
            n2: F32Param::ones(D), wg: Bf16Param::new(FFN * D, s, rng), wu: Bf16Param::new(FFN * D, s, rng),
            wd: Bf16Param::new(D * FFN, (1.0 / (FFN as f32)).sqrt() / (8.0f32).sqrt(), rng),
        }
    }
    fn zero_grad(&self) {
        self.n1.zero_grad(); self.wq.zero_grad(); self.wk.zero_grad(); self.wv.zero_grad(); self.wo.zero_grad();
        self.n2.zero_grad(); self.wg.zero_grad(); self.wu.zero_grad(); self.wd.zero_grad();
    }
    fn step(&self, lr: f32, wd: f32, ib1: f32, ib2: f32) {
        self.n1.step(lr, ib1, ib2); self.wq.step(lr, wd, ib1, ib2); self.wk.step(lr, wd, ib1, ib2);
        self.wv.step(lr, wd, ib1, ib2); self.wo.step(lr, wd, ib1, ib2);
        self.n2.step(lr, ib1, ib2); self.wg.step(lr, wd, ib1, ib2); self.wu.step(lr, wd, ib1, ib2); self.wd.step(lr, wd, ib1, ib2);
    }
}

struct ExecCache {
    x_in: *mut c_void, x1: *mut c_void, r1: *mut c_void, q: *mut c_void, k: *mut c_void, v: *mut c_void, o: *mut c_void, lse: *mut c_void,
    x_mid: *mut c_void, x2: *mut c_void, r2: *mut c_void, g: *mut c_void, u: *mut c_void, sw: *mut c_void,
}
impl ExecCache {
    fn new(max_nt: usize) -> Self {
        Self {
            x_in: d_alloc(max_nt * D * 2), x1: d_alloc(max_nt * D * 2), r1: d_alloc(max_nt * 4),
            q: d_alloc(max_nt * D * 2), k: d_alloc(max_nt * D * 2), v: d_alloc(max_nt * D * 2),
            o: d_alloc(max_nt * D * 2), lse: d_alloc(max_nt * H * 4),
            x_mid: d_alloc(max_nt * D * 2), x2: d_alloc(max_nt * D * 2), r2: d_alloc(max_nt * 4),
            g: d_alloc(max_nt * FFN * 2), u: d_alloc(max_nt * FFN * 2), sw: d_alloc(max_nt * FFN * 2),
        }
    }
}
impl Drop for ExecCache {
    fn drop(&mut self) {
        unsafe {
            cudaFree(self.x_in); cudaFree(self.x1); cudaFree(self.r1); cudaFree(self.q); cudaFree(self.k);
            cudaFree(self.v); cudaFree(self.o); cudaFree(self.lse); cudaFree(self.x_mid); cudaFree(self.x2);
            cudaFree(self.r2); cudaFree(self.g); cudaFree(self.u); cudaFree(self.sw);
        }
    }
}

#[inline] fn lin_fwd(x: *const c_void, w: *const c_void, y: *mut c_void, n: usize, inp: usize, out: usize) {
    unsafe { ab_gemm(1, 0, out as i32, n as i32, inp as i32, w, inp as i32, x, inp as i32, y, out as i32, 0.0); }
}
#[inline] fn lin_bwd_x(dy: *const c_void, w: *const c_void, dx: *mut c_void, n: usize, inp: usize, out: usize, beta: f32) {
    unsafe { ab_gemm(0, 0, inp as i32, n as i32, out as i32, w, inp as i32, dy, out as i32, dx, inp as i32, beta); }
}
#[inline] fn lin_bwd_w(x: *const c_void, dy: *const c_void, dw: *mut c_void, n: usize, inp: usize, out: usize) {
    unsafe { ab_gemm(0, 1, inp as i32, out as i32, n as i32, x, inp as i32, dy, out as i32, dw, inp as i32, 1.0); }
}

struct OuroMini {
    emb: Bf16Param, emb_gf32: *mut c_void, blocks: Vec<BlockW>, fnorm: F32Param, lm_head: Bf16Param, caches: Vec<ExecCache>,
    x_pre: *mut c_void, x_cur: *mut c_void, x_fin: *mut c_void, r_fin: *mut c_void,
    logits: *mut c_void, losses: *mut c_void, ids_d: *mut c_void, tgt_d: *mut c_void,
    dx: *mut c_void, dx_pre: *mut c_void, s1: *mut c_void, s2: *mut c_void,
    dq: *mut c_void, dk_f: *mut c_void, dv_f: *mut c_void, dk: *mut c_void, dv: *mut c_void,
    dg: *mut c_void, du: *mut c_void, dsw: *mut c_void,
}
impl OuroMini {
    fn new(seed: u64, max_nt: usize) -> Self {
        let mut rng = Rng(seed);
        Self {
            emb: Bf16Param::new(V_MAX * D, 0.02, &mut rng), emb_gf32: d_alloc(V_MAX * D * 4),
            blocks: (0..4).map(|_| BlockW::new(&mut rng)).collect(), fnorm: F32Param::ones(D),
            lm_head: Bf16Param::new(V_MAX * D, (1.0 / (D as f32)).sqrt() * 0.5, &mut rng),
            caches: (0..8).map(|_| ExecCache::new(max_nt)).collect(),
            x_pre: d_alloc(max_nt * D * 2), x_cur: d_alloc(max_nt * D * 2), x_fin: d_alloc(max_nt * D * 2),
            r_fin: d_alloc(max_nt * 4), logits: d_alloc(max_nt * V_MAX * 2), losses: d_alloc(max_nt * 4),
            ids_d: d_alloc(max_nt * 2), tgt_d: d_alloc(max_nt * 4), dx: d_alloc(max_nt * D * 2),
            dx_pre: d_alloc(max_nt * D * 2), s1: d_alloc(max_nt * D * 2), s2: d_alloc(max_nt * D * 2),
            dq: d_alloc(max_nt * D * 2), dk_f: d_alloc(max_nt * D * 4), dv_f: d_alloc(max_nt * D * 4),
            dk: d_alloc(max_nt * D * 2), dv: d_alloc(max_nt * D * 2),
            dg: d_alloc(max_nt * FFN * 2), du: d_alloc(max_nt * FFN * 2), dsw: d_alloc(max_nt * FFN * 2),
        }
    }
    fn block_fwd(&self, bi: usize, ci: usize, b: usize, t: usize, l: usize, mode: i32) {
        let (w, c, nt) = (&self.blocks[bi], &self.caches[ci], b * t);
        d2d(c.x_in, self.x_cur, nt * D * 2);
        unsafe {
            drakeyr_v2_rmsnorm_fwd(c.x_in, w.n1.w as *const f32, c.x1, c.r1 as *mut f32, nt as i32, D as i32, 1e-6, null_mut());
            lin_fwd(c.x1, w.wq.w, c.q, nt, D, D); lin_fwd(c.x1, w.wk.w, c.k, nt, D, D); lin_fwd(c.x1, w.wv.w, c.v, nt, D, D);
            ab_rope(c.q, b as i32, t as i32, l as i32, H as i32, DH as i32, mode, 1);
            ab_rope(c.k, b as i32, t as i32, l as i32, H as i32, DH as i32, mode, 1);
            ab_attn_fwd(c.q, c.k, c.v, c.o, c.lse as *mut f32, b as i32, t as i32, l as i32, H as i32, DH as i32, BLK as i32, mode);
            lin_fwd(c.o, w.wo.w, self.s1, nt, D, D); ab_add_bf16(self.x_cur, self.s1, (nt * D) as i64);
            d2d(c.x_mid, self.x_cur, nt * D * 2);
            drakeyr_v2_rmsnorm_fwd(c.x_mid, w.n2.w as *const f32, c.x2, c.r2 as *mut f32, nt as i32, D as i32, 1e-6, null_mut());
            lin_fwd(c.x2, w.wg.w, c.g, nt, D, FFN); lin_fwd(c.x2, w.wu.w, c.u, nt, D, FFN);
            drakeyr_v2_swiglu_fwd(c.g, c.u, c.sw, (nt * FFN) as i64, null_mut());
            lin_fwd(c.sw, w.wd.w, self.s1, nt, FFN, D); ab_add_bf16(self.x_cur, self.s1, (nt * D) as i64);
        }
    }
    fn block_bwd(&self, bi: usize, ci: usize, b: usize, t: usize, l: usize, mode: i32) {
        let (w, c, nt) = (&self.blocks[bi], &self.caches[ci], b * t);
        unsafe {
            lin_bwd_w(c.sw, self.dx, w.wd.g, nt, FFN, D); lin_bwd_x(self.dx, w.wd.w, self.dsw, nt, FFN, D, 0.0);
            drakeyr_v2_swiglu_bwd(c.g, c.u, self.dsw, self.dg, self.du, (nt * FFN) as i64, null_mut());
            lin_bwd_w(c.x2, self.dg, w.wg.g, nt, D, FFN); lin_bwd_w(c.x2, self.du, w.wu.g, nt, D, FFN);
            lin_bwd_x(self.dg, w.wg.w, self.s1, nt, D, FFN, 0.0); lin_bwd_x(self.du, w.wu.w, self.s1, nt, D, FFN, 1.0);
            drakeyr_v2_rmsnorm_bwd(c.x_mid, w.n2.w as *const f32, c.r2 as *const f32, self.s1, self.s2, w.n2.g as *mut f32, nt as i32, D as i32, null_mut());
            ab_add_bf16(self.dx, self.s2, (nt * D) as i64);
            lin_bwd_w(c.o, self.dx, w.wo.g, nt, D, D); lin_bwd_x(self.dx, w.wo.w, self.s1, nt, D, D, 0.0);
            d_zero(self.dk_f, nt * D * 4); d_zero(self.dv_f, nt * D * 4);
            ab_attn_bwd(c.q, c.k, c.v, c.o, self.s1, c.lse as *const f32, self.dq, self.dk_f as *mut f32, self.dv_f as *mut f32, b as i32, t as i32, l as i32, H as i32, DH as i32, BLK as i32, mode);
            ab_f32_to_bf16(self.dk_f as *const f32, self.dk, (nt * D) as i64);
            ab_f32_to_bf16(self.dv_f as *const f32, self.dv, (nt * D) as i64);
            ab_rope(self.dq, b as i32, t as i32, l as i32, H as i32, DH as i32, mode, -1);
            ab_rope(self.dk, b as i32, t as i32, l as i32, H as i32, DH as i32, mode, -1);
            lin_bwd_w(c.x1, self.dq, w.wq.g, nt, D, D); lin_bwd_w(c.x1, self.dk, w.wk.g, nt, D, D); lin_bwd_w(c.x1, self.dv, w.wv.g, nt, D, D);
            lin_bwd_x(self.dq, w.wq.w, self.s1, nt, D, D, 0.0); lin_bwd_x(self.dk, w.wk.w, self.s1, nt, D, D, 1.0); lin_bwd_x(self.dv, w.wv.w, self.s1, nt, D, D, 1.0);
            drakeyr_v2_rmsnorm_bwd(c.x_in, w.n1.w as *const f32, c.r1 as *const f32, self.s1, self.s2, w.n1.g as *mut f32, nt as i32, D as i32, null_mut());
            ab_add_bf16(self.dx, self.s2, (nt * D) as i64);
        }
    }
    fn forward(&self, ids: &[u16], b: usize, t: usize, l: usize, mode: i32) {
        let nt = b * t;
        h2d(self.ids_d, ids);
        unsafe {
            ab_embed_fwd(self.ids_d as *const u16, self.emb.w, self.x_cur, nt as i32, D as i32);
            self.block_fwd(0, 0, b, t, l, mode);
            d2d(self.x_pre, self.x_cur, nt * D * 2);
            for k in 0..K_LOOPS {
                if k > 0 { ab_scale_add_bf16(self.x_cur, self.x_cur, 0.85, self.x_pre, 0.15, (nt * D) as i64); }
                self.block_fwd(1, 1 + 2 * k, b, t, l, mode);
                self.block_fwd(2, 2 + 2 * k, b, t, l, mode);
            }
            self.block_fwd(3, 7, b, t, l, mode);
            drakeyr_v2_rmsnorm_fwd(self.x_cur, self.fnorm.w as *const f32, self.x_fin, self.r_fin as *mut f32, nt as i32, D as i32, 1e-6, null_mut());
            lin_fwd(self.x_fin, self.lm_head.w, self.logits, nt, D, V_MAX);
        }
    }
    fn train_step(&self, ids: &[u16], targets: &[i32], b: usize, t: usize, l: usize, mode: i32, step: i32, lr: f32) -> f32 {
        let nt = b * t;
        let active = targets.iter().filter(|&&x| x >= 0).count().max(1);
        self.emb.zero_grad(); d_zero(self.emb_gf32, V_MAX * D * 4);
        for bl in &self.blocks { bl.zero_grad(); }
        self.fnorm.zero_grad(); self.lm_head.zero_grad();
        self.forward(ids, b, t, l, mode);
        h2d(self.tgt_d, targets);
        unsafe {
            ab_masked_ce(self.logits, self.tgt_d as *const i32, self.losses as *mut f32, nt as i32, V_MAX as i32, 1.0 / active as f32);
            lin_bwd_w(self.x_fin, self.logits, self.lm_head.g, nt, D, V_MAX);
            lin_bwd_x(self.logits, self.lm_head.w, self.s1, nt, D, V_MAX, 0.0);
            drakeyr_v2_rmsnorm_bwd(self.x_cur, self.fnorm.w as *const f32, self.r_fin as *const f32, self.s1, self.dx, self.fnorm.g as *mut f32, nt as i32, D as i32, null_mut());
            self.block_bwd(3, 7, b, t, l, mode);
            d_zero(self.dx_pre, nt * D * 2);
            for k in (0..K_LOOPS).rev() {
                self.block_bwd(2, 2 + 2 * k, b, t, l, mode);
                self.block_bwd(1, 1 + 2 * k, b, t, l, mode);
                if k > 0 {
                    ab_scale_add_bf16(self.dx_pre, self.dx_pre, 1.0, self.dx, 0.15, (nt * D) as i64);
                    ab_scale_add_bf16(self.dx, self.dx, 0.85, self.dx, 0.0, (nt * D) as i64);
                }
            }
            ab_add_bf16(self.dx, self.dx_pre, (nt * D) as i64);
            self.block_bwd(0, 0, b, t, l, mode);
            ab_embed_bwd(self.ids_d as *const u16, self.dx, self.emb_gf32 as *mut f32, nt as i32, D as i32);
            ab_f32_to_bf16(self.emb_gf32 as *const f32, self.emb.g, (V_MAX * D) as i64);
        }
        let ib1 = 1.0 / (1.0 - 0.9f32.powi(step));
        let ib2 = 1.0 / (1.0 - 0.95f32.powi(step));
        self.emb.step(lr, 0.0, ib1, ib2);
        for bl in &self.blocks { bl.step(lr, 0.02, ib1, ib2); }
        self.fnorm.step(lr, ib1, ib2); self.lm_head.step(lr, 0.02, ib1, ib2);
        let mut lhost = vec![0.0f32; nt]; d2h(&mut lhost, self.losses);
        lhost.iter().sum::<f32>() / active as f32
    }
    fn infer_slots(&self, ids: &[u16], l_pref: usize, mode: i32, start: usize, end: usize) -> Vec<(u16, f32)> {
        self.forward(ids, 1, ids.len(), l_pref, mode);
        let n_slots = end - start;
        let mut raw = vec![0u16; n_slots * V_MAX];
        let ptr = unsafe { (self.logits as *const u16).add(start * V_MAX) as *const c_void };
        d2h(&mut raw, ptr);
        let mut out = Vec::with_capacity(n_slots);
        for s in 0..n_slots {
            let row = &raw[s * V_MAX..(s + 1) * V_MAX];
            let (mut best_i, mut best_v) = (END, f32::NEG_INFINITY);
            for j in 0..V_MAX {
                if (DOC as usize..264).contains(&j) && j != END as usize { continue; }
                let v = bf16_to_f32(row[j]);
                if v > best_v { best_v = v; best_i = j as u16; }
            }
            let mut sum = 0.0f32;
            for j in 0..V_MAX {
                if (DOC as usize..264).contains(&j) && j != END as usize { continue; }
                sum += (bf16_to_f32(row[j]) - best_v).exp();
            }
            out.push((best_i, 1.0 / sum.max(1e-20)));
        }
        out
    }
}
impl Drop for OuroMini {
    fn drop(&mut self) {
        unsafe {
            cudaFree(self.emb_gf32); cudaFree(self.x_pre); cudaFree(self.x_cur); cudaFree(self.x_fin);
            cudaFree(self.r_fin); cudaFree(self.logits); cudaFree(self.losses); cudaFree(self.ids_d);
            cudaFree(self.tgt_d); cudaFree(self.dx); cudaFree(self.dx_pre); cudaFree(self.s1); cudaFree(self.s2);
            cudaFree(self.dq); cudaFree(self.dk_f); cudaFree(self.dv_f); cudaFree(self.dk); cudaFree(self.dv);
            cudaFree(self.dg); cudaFree(self.du); cudaFree(self.dsw);
        }
    }
}

fn build_synthetic_dataset() -> (Vocab, Vec<Vec<u16>>) {
    let people = ["Maya", "Liam", "Zoe", "Noah", "Iris", "Leo", "Ruby", "Cole", "Kira", "Evan", "Tara", "Eli"];
    let objs = ["brass key", "silver key", "blue badge", "gold coin", "notebook", "receipt", "compass", "lantern", "wrench", "watch"];
    let places = ["drawer", "counter", "cabinet", "shelf", "toolbox", "backpack", "locker", "desk", "crate", "pocket"];
    let mut raw_texts = Vec::new();
    let mut convs: Vec<Vec<(String, String)>> = Vec::new();
    let mut prng = Rng(0x517c_c1b7_2722_0a95);
    for i in 0..500usize {
        let p1 = people[(prng.next_u64() as usize) % (people.len() - 2)];
        let mut p2 = people[(prng.next_u64() as usize) % (people.len() - 2)];
        while p2 == p1 { p2 = people[(prng.next_u64() as usize) % (people.len() - 2)]; }
        let o1 = objs[(prng.next_u64() as usize) % objs.len()];
        let mut o2 = objs[(prng.next_u64() as usize) % objs.len()];
        while o2 == o1 { o2 = objs[(prng.next_u64() as usize) % objs.len()]; }
        let l1 = places[(prng.next_u64() as usize) % places.len()];
        let mut l2 = places[(prng.next_u64() as usize) % places.len()];
        while l2 == l1 { l2 = places[(prng.next_u64() as usize) % places.len()]; }
        let mut l3 = places[(prng.next_u64() as usize) % places.len()];
        while l3 == l1 || l3 == l2 { l3 = places[(prng.next_u64() as usize) % places.len()]; }
        let u1 = format!("{p1} put the {o1} in the {l1}, and {p2} left the {o2} on the {l2}. Where was the {o1}?");
        let a1 = format!("The {o1} was in the {l1}.");
        let (u2, a2) = if i % 2 == 0 {
            (format!("Later {p1} moved the {o1} to the {l3}. Where is {p2}'s {o2} now?"),
             format!("{p2}'s {o2} is still on the {l2}; only the {o1} moved to the {l3}."))
        } else {
            (format!("Later {p1} moved the {o1} to the {l3}. Where is the {o1} now?"),
             format!("The {o1} is now in the {l3}."))
        };
        convs.push(vec![(u1, a1), (u2, a2)]);
    }
    for a in 2usize..=12 {
        for b in 2usize..=10 {
            if (a == 9 && b == 6) || (a == 6 && b == 9) { continue; }
            let prod = a * b;
            let prev = (b - 1) * a;
            let c = [7usize, 8, 9, 11, 12, 13][(a * 5 + b * 3) % 6];
            if prod <= c + 2 || (prod == 54 && c == 11) { continue; }
            let diff = prod - c;
            let q1 = format!("If 1 item costs ${a} and I buy {b} items, how much is that?");
            let a1 = format!("{} * ${a} = ${prev}, and ${prev} + ${a} = ${prod}, so {b} * ${a} = ${prod}.", b - 1);
            let q2 = format!("Now subtract a ${c} discount.");
            let a2 = format!("${prod} - ${c} = ${diff}.");
            convs.push(vec![(q1, a1), (q2, a2)]);
        }
    }
    for c in &convs { for (u, a) in c { raw_texts.push(u.clone()); raw_texts.push(a.clone()); } }
    // Ensure blind test words ("Tara", "Eli") exist in the shared vocab without ever appearing in training pairs!
    raw_texts.push("Tara Eli silver key receipt pocket notebook notebooks".into());
    let vocab = Vocab::build_from(&raw_texts);
    let mut docs = Vec::new();
    for c in &convs {
        let mut d = vec![DOC];
        for (u, a) in c { d.push(USER); vocab.encode(u, &mut d); d.push(ANSWER); vocab.encode(a, &mut d); d.push(END); }
        if d.len() <= L_SEQ { docs.push(d); }
    }
    (vocab, docs)
}

fn build_causal_batch(docs: &[Vec<u16>], b: usize, rng: &mut Rng) -> (Vec<u16>, Vec<i32>) {
    let (mut ids, mut tgt) = (vec![END; b * L_SEQ], vec![-1i32; b * L_SEQ]);
    for bi in 0..b {
        let doc = &docs[(rng.next_u64() as usize) % docs.len()];
        let mut in_ans = false;
        for (t, &tok) in doc.iter().take(L_SEQ).enumerate() {
            ids[bi * L_SEQ + t] = tok;
            if tok == ANSWER { in_ans = true; }
            else if tok == USER || tok == DOC { in_ans = false; }
            if in_ans && t + 1 < doc.len().min(L_SEQ) { tgt[bi * L_SEQ + t] = doc[t + 1] as i32; }
            if tok == END { in_ans = false; }
        }
    }
    (ids, tgt)
}

fn build_hybrid_bd3_batch(docs: &[Vec<u16>], b: usize, rng: &mut Rng) -> (Vec<u16>, Vec<i32>) {
    let t2 = 2 * L_SEQ;
    let (mut ids, mut tgt) = (vec![END; b * t2], vec![-1i32; b * t2]);
    for bi in 0..b {
        let doc = &docs[(rng.next_u64() as usize) % docs.len()];
        let n = doc.len().min(L_SEQ);
        let (mut is_ans, mut in_ans, mut cur_len) = ([false; L_SEQ], false, 0usize);
        for t in 0..n {
            let tok = doc[t];
            ids[bi * t2 + t] = tok; ids[bi * t2 + L_SEQ + t] = tok;
            if tok == ANSWER { in_ans = true; if t + 1 < n { tgt[bi * t2 + t] = doc[t + 1] as i32; } continue; }
            if tok == USER || tok == DOC { in_ans = false; continue; }
            if in_ans {
                is_ans[t] = true; cur_len = t + 1;
                if t + 1 < n { tgt[bi * t2 + t] = doc[t + 1] as i32; }
                if tok == END { in_ans = false; }
            }
        }
        let end_blk = ((cur_len + BLK - 1) / BLK) * BLK;
        for t in cur_len..end_blk.min(L_SEQ) { is_ans[t] = true; }
        for blk_start in (0..L_SEQ).step_by(BLK) {
            let (mut ans_pos, mut cnt) = ([0usize; BLK], 0usize);
            for j in 0..BLK { if is_ans[blk_start + j] { ans_pos[cnt] = blk_start + j; cnt += 1; } }
            if cnt == 0 { continue; }
            let r = rng.f32();
            let p_mask = if r < 0.45 { 1.0 } else if r < 0.70 { 0.75 } else if r < 0.85 { 0.50 } else { 0.25 };
            let mut any = false;
            for idx in 0..cnt {
                let pos = ans_pos[idx];
                if rng.f32() < p_mask { ids[bi * t2 + L_SEQ + pos] = MASK_TOK; tgt[bi * t2 + L_SEQ + pos] = ids[bi * t2 + pos] as i32; any = true; }
            }
            if !any {
                let pos = ans_pos[(rng.next_u64() as usize) % cnt];
                ids[bi * t2 + L_SEQ + pos] = MASK_TOK; tgt[bi * t2 + L_SEQ + pos] = ids[bi * t2 + pos] as i32;
            }
        }
    }
    (ids, tgt)
}

fn gen_causal(m: &OuroMini, vocab: &Vocab, hist: &[u16], max_new: usize) -> (String, usize, usize, f64) {
    let (mut toks, mut gen, mut passes) = (hist.to_vec(), Vec::new(), 0usize);
    let t0 = Instant::now();
    for _ in 0..max_new {
        if toks.len() >= 200 { break; }
        let res = m.infer_slots(&toks, toks.len(), 0, toks.len() - 1, toks.len());
        passes += 1;
        let nxt = res[0].0;
        if nxt == END || nxt == DOC || nxt == USER { break; }
        toks.push(nxt); gen.push(nxt);
    }
    sync();
    (vocab.decode(&gen), gen.len(), passes, t0.elapsed().as_secs_f64() * 1e3)
}

fn gen_block_diff_antistutter(m: &OuroMini, vocab: &Vocab, hist: &[u16], max_new: usize, contig_th: f32) -> (String, usize, usize, f64) {
    let (mut toks, mut gen, mut passes, mut hit_end) = (hist.to_vec(), Vec::new(), 0usize, false);
    let t0 = Instant::now();
    while gen.len() < max_new && !hit_end && toks.len() + BLK <= 200 {
        let pref = toks.len();
        for _ in 0..BLK { toks.push(MASK_TOK); }
        let mut filled = [false; BLK];
        for _ in 0..BLK {
            if filled.iter().all(|&f| f) { break; }
            let preds = m.infer_slots(&toks, pref, 2, pref, pref + BLK);
            passes += 1;
            let (mut committed, mut best_j, mut best_p, mut best_tok) = (false, 0usize, -1.0f32, END);
            let mut prefix_open = true;
            let mut prev_tok = if pref > 0 { toks[pref - 1] } else { DOC };
            for j in 0..BLK {
                if filled[j] { prev_tok = toks[pref + j]; continue; }
                let (tok, prob) = preds[j];
                if prob > best_p { best_p = prob; best_j = j; best_tok = tok; }
                let req = if prefix_open { contig_th } else { 0.92 };
                let dup_block = tok == prev_tok && prob < 0.96;
                if prob >= req && !dup_block {
                    toks[pref + j] = tok; filled[j] = true; prev_tok = tok; committed = true;
                } else { prefix_open = false; }
            }
            if !committed { toks[pref + best_j] = best_tok; filled[best_j] = true; }
        }
        for j in 0..BLK {
            let tok = toks[pref + j];
            if tok == END || tok == DOC || tok == USER { toks.truncate(pref + j); hit_end = true; break; }
            gen.push(tok);
        }
    }
    sync();
    (vocab.decode(&gen), gen.len(), passes, t0.elapsed().as_secs_f64() * 1e3)
}

fn eval_suite(label: &str, m: &OuroMini, vocab: &Vocab, use_diff: bool) {
    println!("\n=== UNSEEN BLIND SUITE: {label} ===");
    let (mut tot_toks, mut tot_passes, mut tot_ms, mut pass_cnt) = (0usize, 0usize, 0.0f64, 0usize);
    let mut run = |name: &str, turns: &[&str]| -> Vec<String> {
        let (mut hist, mut outs) = (vec![DOC], Vec::new());
        for &u in turns {
            hist.push(USER); vocab.encode(u, &mut hist); hist.push(ANSWER);
            let (ans, ntok, npass, ms) = if use_diff { gen_block_diff_antistutter(m, vocab, &hist, 64, 0.65) } else { gen_causal(m, vocab, &hist, 64) };
            tot_toks += ntok; tot_passes += npass; tot_ms += ms;
            println!("  [{name}] ({ntok} tok, {npass} pass, {ms:.1} ms) A: {ans}");
            vocab.encode(&ans, &mut hist); hist.push(END);
            outs.push(ans);
        }
        outs
    };
    let e = run("1.EntitySwap", &[
        "Tara put the silver key in the drawer, and Eli left the receipt on the shelf. Where was the silver key?",
        "Later Tara moved the silver key to the pocket. Where is Eli's receipt now?",
    ]);
    if e[0].contains("silver key") && e[0].contains("drawer") { pass_cnt += 1; }
    if e[1].contains("receipt") && e[1].contains("shelf") && e[1].contains("pocket") { pass_cnt += 1; }
    let cm = run("2.CarryMath", &[
        "If 1 item costs $9 and I buy 6 items, how much is that?",
        "Now subtract a $11 discount.",
    ]);
    if cm[0].contains("5 * $9 = $45") { pass_cnt += 1; }
    if cm[0].contains("54") && cm[1].contains("43") { pass_cnt += 1; }
    println!(
        "  >> SUMMARY [{label}]: checks={pass_cnt}/4 | tokens={tot_toks} | fwd_passes={tot_passes} ({:.2} pass/tok) | wall={:.1} ms ({:.1} tok/s)",
        tot_passes as f64 / tot_toks.max(1) as f64, tot_ms, tot_toks as f64 / (tot_ms * 1e-3).max(1e-6)
    );
}

fn main() {
    unsafe { ab_init(); }
    let (vocab, docs) = build_synthetic_dataset();
    let (steps, b) = (1500usize, 16usize);
    println!("=== drakeyr-sm120-gdn Specialized Variant: Hybrid Causal + Block-4 Pseudo-Diffusion Ouro ===");
    println!("Engine: drakeyr_sm120_v2.lib (RMSNorm + Vec8 SwiGLU + BitSplit8 AdamW) | docs={} | d={D} K={K_LOOPS} (8L) | steps={steps}", docs.len());

    // Original Baseline: Plain Causal Ouro AR
    println!("\n[Training Model A: Original Causal Ouro AR (mode=0)]...");
    let ma = OuroMini::new(20261216, b * 2 * L_SEQ);
    let mut rng_a = Rng(101);
    let ta0 = Instant::now();
    for s in 1..=steps {
        let p = s as f32 / steps as f32;
        let lr = if s <= 50 { 2.5e-3 * (s as f32 / 50.0) } else { 2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())) };
        let (ids, tgt) = build_causal_batch(&docs, b, &mut rng_a);
        let loss = ma.train_step(&ids, &tgt, b, L_SEQ, L_SEQ, 0, s as i32, lr);
        if s == 1 || s % 500 == 0 || s == steps { println!("  [Model A Causal] step {:4}/{steps} loss={:.4} elapsed={:.1}s", s, loss, ta0.elapsed().as_secs_f64()); }
    }
    eval_suite("MODEL A: Original Plain Causal Ouro AR (1 tok/pass)", &ma, &vocab, false);
    drop(ma);

    // Improved Specialized Variant: Hybrid Causal + Block-4 Pseudo-Diffusion Ouro
    println!("\n[Training Model B: Hybrid Causal + Block-4 Pseudo-Diffusion Ouro (mode=1)]...");
    let mb = OuroMini::new(20261216, b * 2 * L_SEQ);
    let mut rng_b = Rng(101);
    let tb0 = Instant::now();
    for s in 1..=steps {
        let p = s as f32 / steps as f32;
        let lr = if s <= 50 { 2.5e-3 * (s as f32 / 50.0) } else { 2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())) };
        let (ids, tgt) = build_hybrid_bd3_batch(&docs, b, &mut rng_b);
        let loss = mb.train_step(&ids, &tgt, b, 2 * L_SEQ, L_SEQ, 1, s as i32, lr);
        if s == 1 || s % 500 == 0 || s == steps { println!("  [Model B Hybrid] step {:4}/{steps} loss={:.4} elapsed={:.1}s", s, loss, tb0.elapsed().as_secs_f64()); }
    }
    eval_suite("MODEL B0: Hybrid Ouro -> Plain Causal Decode (1 tok/pass)", &mb, &vocab, false);
    eval_suite("MODEL B1: Hybrid Ouro -> Anti-Stutter Block-4 Pseudo-Diffusion", &mb, &vocab, true);
}
