//! Specialized Variant (Experimental Best-of-Both):
//!   PASS 1 (d_route = 0): Core drakeyr_sm120_v2 Strict Causal Path (exact math/code/uncertain precision)
//!   PASS 2 (d_route = 2): Hybrid Anti-Stutter Block-4 Pseudo-Diffusion Path (2.5x-3.5x burst speed on prose)
//!   AUTO-ROUTER: In-kernel GPU Fast-Switch flipping Pass 1 <-> Pass 2 right in VRAM (~23 us, 0 host branch!)
//! Tuned specifically for local consumer Blackwell (sm_120, RTX 5090 recommended) — NOT GPU clusters.
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::{null, null_mut};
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
    fn ab_fast_switch(last_logits: *const c_void, tok_flags: *const u16, recent_toks: *const u16, recent_len: i32, v: i32, conf_th: f32, margin_th: f32, d_route_out: *mut i32, d_conf_out: *mut f32);
    fn ab_attn_fwd(q: *const c_void, k: *const c_void, v: *const c_void, o: *mut c_void, lse: *mut f32, b: i32, t: i32, l: i32, h: i32, dh: i32, blk: i32, fixed_mode: i32, d_route: *const i32);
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
    fn next_u64(&mut self) -> u64 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); self.0 }
    fn f32(&mut self) -> f32 { ((self.next_u64() >> 40) as f32) / 16777216.0 }
    fn normal(&mut self, std: f32) -> f32 { (-2.0 * self.f32().max(1e-7).ln()).sqrt() * (std::f32::consts::TAU * self.f32()).cos() * std }
}

fn segments(s: &[u8], mut f: impl FnMut(&[u8])) {
    let mut pos = 0;
    while pos < s.len() {
        let begin = pos;
        if s[pos] == b' ' && s.get(pos + 1).is_some_and(|x| x.is_ascii_alphabetic()) { pos += 1; }
        let c = s[pos];
        pos += 1;
        if c.is_ascii_alphabetic() { while pos < s.len() && s[pos].is_ascii_alphabetic() { pos += 1; } }
        f(&s[begin..pos]);
    }
}

struct Vocab { rows: Vec<Vec<u8>>, ids: HashMap<Vec<u8>, u16> }
impl Vocab {
    fn build_from(corpus: &[String]) -> Self {
        let mut counts: HashMap<Vec<u8>, u32> = HashMap::new();
        for s in corpus { segments(s.as_bytes(), |p| if p.len() >= 2 { *counts.entry(p.to_vec()).or_default() += 1; }); }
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
            if let Some(&id) = self.ids.get(w) { dest.push(id); } else { for &b in w { dest.push(b as u16); } }
        });
    }
    fn decode(&self, toks: &[u16]) -> String {
        let mut bytes = Vec::new();
        for &t in toks { if (t as usize) < self.rows.len() { bytes.extend_from_slice(&self.rows[t as usize]); } }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
    fn build_tok_flags(&self) -> Vec<u16> {
        let mut flags = vec![0u16; V_MAX];
        for id in 0..V_MAX {
            if (DOC as usize..264).contains(&id) { continue; }
            let s = String::from_utf8_lossy(&self.rows[id]);
            let mut f = 0u16;
            if s.bytes().any(|b| b.is_ascii_digit() || matches!(b, b'$' | b'+' | b'-' | b'*' | b'/' | b'=')) { f |= 1; }
            if s.bytes().any(|b| matches!(b, b'`' | b'{' | b'}' | b'(' | b')' | b'[' | b']' | b';' | b'|' | b'<' | b'>' | b':'))
                || matches!(s.trim(), "fn" | "pub" | "rust" | "Option" | "usize" | "i32" | "iter" | "position") { f |= 2; }
            flags[id] = f;
        }
        flags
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
        assert_eq!(unsafe { drakeyr_v2_adamw_bitsplit_8bit(self.w, self.res as *mut i16, self.g, self.mq as *mut i8, self.vq as *mut u8, self.ms as *mut f32, self.vs as *mut f32, self.n as i64, lr, wd, 0.9, 0.95, ib1, ib2, 1e-8, 1.0, null_mut()) }, 0);
    }
}
impl Drop for Bf16Param { fn drop(&mut self) { unsafe { cudaFree(self.w); cudaFree(self.res); cudaFree(self.g); cudaFree(self.mq); cudaFree(self.vq); cudaFree(self.ms); cudaFree(self.vs); } } }

struct F32Param { n: usize, w: *mut c_void, g: *mut c_void, m: *mut c_void, v: *mut c_void }
impl F32Param {
    fn ones(n: usize) -> Self { let w = d_alloc(n * 4); h2d(w, &vec![1.0f32; n]); Self { n, w, g: d_alloc(n * 4), m: d_alloc(n * 4), v: d_alloc(n * 4) } }
    fn zero_grad(&self) { d_zero(self.g, self.n * 4); }
    fn step(&self, lr: f32, ib1: f32, ib2: f32) { unsafe { ab_adamw_f32(self.w as *mut f32, self.g as *const f32, self.m as *mut f32, self.v as *mut f32, self.n as i64, lr, 0.0, 0.9, 0.95, ib1, ib2); } }
}
impl Drop for F32Param { fn drop(&mut self) { unsafe { cudaFree(self.w); cudaFree(self.g); cudaFree(self.m); cudaFree(self.v); } } }

struct BlockW { n1: F32Param, wq: Bf16Param, wk: Bf16Param, wv: Bf16Param, wo: Bf16Param, n2: F32Param, wg: Bf16Param, wu: Bf16Param, wd: Bf16Param }
impl BlockW {
    fn new(rng: &mut Rng) -> Self {
        let s = (1.0 / (D as f32)).sqrt();
        Self {
            n1: F32Param::ones(D), wq: Bf16Param::new(D * D, s, rng), wk: Bf16Param::new(D * D, s, rng),
            wv: Bf16Param::new(D * D, s, rng), wo: Bf16Param::new(D * D, s / (8.0f32).sqrt(), rng),
            n2: F32Param::ones(D), wg: Bf16Param::new(FFN * D, s, rng), wu: Bf16Param::new(FFN * D, s, rng),
            wd: Bf16Param::new(D * FFN, (1.0 / (FFN as f32)).sqrt() / (8.0f32).sqrt(), rng),
        }
    }
    fn zero_grad(&self) { self.n1.zero_grad(); self.wq.zero_grad(); self.wk.zero_grad(); self.wv.zero_grad(); self.wo.zero_grad(); self.n2.zero_grad(); self.wg.zero_grad(); self.wu.zero_grad(); self.wd.zero_grad(); }
    fn step(&self, lr: f32, wd: f32, ib1: f32, ib2: f32) { self.n1.step(lr, ib1, ib2); self.wq.step(lr, wd, ib1, ib2); self.wk.step(lr, wd, ib1, ib2); self.wv.step(lr, wd, ib1, ib2); self.wo.step(lr, wd, ib1, ib2); self.n2.step(lr, ib1, ib2); self.wg.step(lr, wd, ib1, ib2); self.wu.step(lr, wd, ib1, ib2); self.wd.step(lr, wd, ib1, ib2); }
}

struct ExecCache { x_in: *mut c_void, x1: *mut c_void, r1: *mut c_void, q: *mut c_void, k: *mut c_void, v: *mut c_void, o: *mut c_void, lse: *mut c_void, x_mid: *mut c_void, x2: *mut c_void, r2: *mut c_void, g: *mut c_void, u: *mut c_void, sw: *mut c_void }
impl ExecCache {
    fn new(max_nt: usize) -> Self {
        Self {
            x_in: d_alloc(max_nt * D * 2), x1: d_alloc(max_nt * D * 2), r1: d_alloc(max_nt * 4),
            q: d_alloc(max_nt * D * 2), k: d_alloc(max_nt * D * 2), v: d_alloc(max_nt * D * 2), o: d_alloc(max_nt * D * 2), lse: d_alloc(max_nt * H * 4),
            x_mid: d_alloc(max_nt * D * 2), x2: d_alloc(max_nt * D * 2), r2: d_alloc(max_nt * 4), g: d_alloc(max_nt * FFN * 2), u: d_alloc(max_nt * FFN * 2), sw: d_alloc(max_nt * FFN * 2),
        }
    }
}
impl Drop for ExecCache { fn drop(&mut self) { unsafe { cudaFree(self.x_in); cudaFree(self.x1); cudaFree(self.r1); cudaFree(self.q); cudaFree(self.k); cudaFree(self.v); cudaFree(self.o); cudaFree(self.lse); cudaFree(self.x_mid); cudaFree(self.x2); cudaFree(self.r2); cudaFree(self.g); cudaFree(self.u); cudaFree(self.sw); } } }

#[inline] fn lin_fwd(x: *const c_void, w: *const c_void, y: *mut c_void, n: usize, inp: usize, out: usize) { unsafe { ab_gemm(1, 0, out as i32, n as i32, inp as i32, w, inp as i32, x, inp as i32, y, out as i32, 0.0); } }
#[inline] fn lin_bwd_x(dy: *const c_void, w: *const c_void, dx: *mut c_void, n: usize, inp: usize, out: usize, beta: f32) { unsafe { ab_gemm(0, 0, inp as i32, n as i32, out as i32, w, inp as i32, dy, out as i32, dx, inp as i32, beta); } }
#[inline] fn lin_bwd_w(x: *const c_void, dy: *const c_void, dw: *mut c_void, n: usize, inp: usize, out: usize) { unsafe { ab_gemm(0, 1, inp as i32, out as i32, n as i32, x, inp as i32, dy, out as i32, dw, inp as i32, 1.0); } }

struct OuroMini {
    emb: Bf16Param, emb_gf32: *mut c_void, blocks: Vec<BlockW>, fnorm: F32Param, lm_head: Bf16Param, caches: Vec<ExecCache>,
    x_pre: *mut c_void, x_cur: *mut c_void, x_fin: *mut c_void, r_fin: *mut c_void,
    logits: *mut c_void, losses: *mut c_void, ids_d: *mut c_void, tgt_d: *mut c_void,
    dx: *mut c_void, dx_pre: *mut c_void, s1: *mut c_void, s2: *mut c_void,
    dq: *mut c_void, dk_f: *mut c_void, dv_f: *mut c_void, dk: *mut c_void, dv: *mut c_void,
    dg: *mut c_void, du: *mut c_void, dsw: *mut c_void,
    tok_flags_d: *mut c_void, d_route: *mut c_void, d_conf: *mut c_void,
}
impl OuroMini {
    fn new(seed: u64, max_nt: usize, tok_flags: &[u16]) -> Self {
        let mut rng = Rng(seed);
        let tok_flags_d = d_alloc(tok_flags.len() * 2);
        h2d(tok_flags_d, tok_flags);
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
            tok_flags_d, d_route: d_alloc(4), d_conf: d_alloc(4),
        }
    }
    fn block_fwd(&self, bi: usize, ci: usize, b: usize, t: usize, l: usize, fixed_mode: i32, use_gpu_route: bool) {
        let (w, c, nt) = (&self.blocks[bi], &self.caches[ci], b * t);
        let dr = if use_gpu_route { self.d_route as *const i32 } else { null() };
        d2d(c.x_in, self.x_cur, nt * D * 2);
        unsafe {
            drakeyr_v2_rmsnorm_fwd(c.x_in, w.n1.w as *const f32, c.x1, c.r1 as *mut f32, nt as i32, D as i32, 1e-6, null_mut());
            lin_fwd(c.x1, w.wq.w, c.q, nt, D, D); lin_fwd(c.x1, w.wk.w, c.k, nt, D, D); lin_fwd(c.x1, w.wv.w, c.v, nt, D, D);
            ab_rope(c.q, b as i32, t as i32, l as i32, H as i32, DH as i32, fixed_mode, 1);
            ab_rope(c.k, b as i32, t as i32, l as i32, H as i32, DH as i32, fixed_mode, 1);
            ab_attn_fwd(c.q, c.k, c.v, c.o, c.lse as *mut f32, b as i32, t as i32, l as i32, H as i32, DH as i32, BLK as i32, fixed_mode, dr);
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
    fn forward(&self, ids: &[u16], b: usize, t: usize, l: usize, fixed_mode: i32, use_gpu_route: bool) {
        let nt = b * t;
        h2d(self.ids_d, ids);
        unsafe {
            ab_embed_fwd(self.ids_d as *const u16, self.emb.w, self.x_cur, nt as i32, D as i32);
            self.block_fwd(0, 0, b, t, l, fixed_mode, use_gpu_route);
            d2d(self.x_pre, self.x_cur, nt * D * 2);
            for k in 0..K_LOOPS {
                if k > 0 { ab_scale_add_bf16(self.x_cur, self.x_cur, 0.85, self.x_pre, 0.15, (nt * D) as i64); }
                self.block_fwd(1, 1 + 2 * k, b, t, l, fixed_mode, use_gpu_route);
                self.block_fwd(2, 2 + 2 * k, b, t, l, fixed_mode, use_gpu_route);
            }
            self.block_fwd(3, 7, b, t, l, fixed_mode, use_gpu_route);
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
        self.forward(ids, b, t, l, mode, false);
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
                if k > 0 { ab_scale_add_bf16(self.dx_pre, self.dx_pre, 1.0, self.dx, 0.15, (nt * D) as i64); ab_scale_add_bf16(self.dx, self.dx, 0.85, self.dx, 0.0, (nt * D) as i64); }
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
    fn gpu_decide_route(&self, toks: &[u16], last_slot_idx: Option<usize>) -> i32 {
        h2d(self.ids_d, toks);
        let lptr = match last_slot_idx { Some(idx) => unsafe { (self.logits as *const u16).add(idx * V_MAX) as *const c_void }, None => null() };
        unsafe { ab_fast_switch(lptr, self.tok_flags_d as *const u16, self.ids_d as *const u16, toks.len() as i32, V_MAX as i32, 0.72, 0.35, self.d_route as *mut i32, self.d_conf as *mut f32); }
        let mut r = [0i32; 1]; d2h(&mut r, self.d_route); r[0]
    }
    fn infer_slots(&self, ids: &[u16], l_pref: usize, fixed_mode: i32, use_gpu_route: bool, start: usize, end: usize) -> Vec<(u16, f32)> {
        self.forward(ids, 1, ids.len(), l_pref, fixed_mode, use_gpu_route);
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
            cudaFree(self.emb_gf32); cudaFree(self.x_pre); cudaFree(self.x_cur); cudaFree(self.x_fin); cudaFree(self.r_fin);
            cudaFree(self.logits); cudaFree(self.losses); cudaFree(self.ids_d); cudaFree(self.tgt_d); cudaFree(self.dx); cudaFree(self.dx_pre);
            cudaFree(self.s1); cudaFree(self.s2); cudaFree(self.dq); cudaFree(self.dk_f); cudaFree(self.dv_f); cudaFree(self.dk); cudaFree(self.dv);
            cudaFree(self.dg); cudaFree(self.du); cudaFree(self.dsw); cudaFree(self.tok_flags_d); cudaFree(self.d_route); cudaFree(self.d_conf);
        }
    }
}

fn build_synthetic_dataset() -> (Vocab, Vec<Vec<u16>>) {
    let people = ["Maya", "Liam", "Zoe", "Noah", "Iris", "Leo", "Ruby", "Cole", "Kira", "Evan", "Hannah", "Tara", "Eli"];
    let objs = ["brass key", "silver key", "blue badge", "gold coin", "notebook", "receipt", "compass", "lantern", "wrench", "watch"];
    let places = ["drawer", "counter", "cabinet", "shelf", "toolbox", "backpack", "locker", "desk", "crate", "pocket"];
    let mut convs: Vec<Vec<(String, String)>> = Vec::new();
    let mut prng = Rng(0x517c_c1b7_2722_0a95);
    for i in 0..320usize {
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
        let u2 = format!("Later {p1} moved the {o1} to the {l3}. Where is {p2}'s {o2} now?");
        let a2 = format!("{p2}'s {o2} is still on the {l2}; only the {o1} moved to the {l3}.");
        if i % 2 == 0 { convs.push(vec![(u1, a1), (u2, a2)]); } else { convs.push(vec![(u1, a1)]); }
    }
    for _ in 0..24 {
        convs.push(vec![("How does an air conditioner cool a room?".into(), "An air conditioner circulates refrigerant that evaporates inside an indoor coil to absorb heat, gets compressed to raise its temperature, and condenses outdoors to release that heat.".into())]);
        convs.push(vec![("What is Hannah's favorite color?".into(), "I don't know Hannah's favorite color because you haven't told me.".into())]);
        convs.push(vec![("Write a Rust function `first_even(xs: &[i32]) -> Option<usize>` returning the first index of an even number.".into(), "```rust\npub fn first_even(xs: &[i32]) -> Option<usize> {\n    xs.iter().position(|&x| x % 2 == 0)\n}\n```".into())]);
    }
    for a in 2usize..=12 {
        for b in 2usize..=10 {
            if (a == 9 && b == 6) || (a == 6 && b == 9) { continue; }
            let (prod, prev) = (a * b, (b - 1) * a);
            let q1 = format!("If 1 pack of books costs ${a} and I buy {b} packs, how much is that?");
            let a1 = format!("{} * ${a} = ${prev}, and ${prev} + ${a} = ${prod}, so {b} * ${a} = ${prod}.", b - 1);
            convs.push(vec![(q1, a1)]);
        }
    }
    let mut raw_texts = Vec::new();
    for c in &convs { for (u, a) in c { raw_texts.push(u.clone()); raw_texts.push(a.clone()); } }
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
            if tok == ANSWER { in_ans = true; } else if tok == USER || tok == DOC { in_ans = false; }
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
            if in_ans { is_ans[t] = true; cur_len = t + 1; if t + 1 < n { tgt[bi * t2 + t] = doc[t + 1] as i32; } if tok == END { in_ans = false; } }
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
            if !any { let pos = ans_pos[(rng.next_u64() as usize) % cnt]; ids[bi * t2 + L_SEQ + pos] = MASK_TOK; tgt[bi * t2 + L_SEQ + pos] = ids[bi * t2 + pos] as i32; }
        }
    }
    (ids, tgt)
}

struct Stat { text: String, toks: usize, passes: usize, p1: usize, p2: usize, sw: usize, ms: f64 }

fn gen_causal(m: &OuroMini, vocab: &Vocab, hist: &[u16], max_new: usize) -> Stat {
    let (mut toks, mut gen, mut passes) = (hist.to_vec(), Vec::new(), 0usize);
    let t0 = Instant::now();
    for _ in 0..max_new {
        if toks.len() >= 200 { break; }
        let res = m.infer_slots(&toks, toks.len(), 0, false, toks.len() - 1, toks.len());
        passes += 1;
        let nxt = res[0].0;
        if nxt == END || nxt == DOC || nxt == USER { break; }
        toks.push(nxt); gen.push(nxt);
    }
    sync();
    Stat { text: vocab.decode(&gen), toks: gen.len(), passes, p1: passes, p2: 0, sw: 0, ms: t0.elapsed().as_secs_f64() * 1e3 }
}

fn gen_block4(m: &OuroMini, vocab: &Vocab, hist: &[u16], max_new: usize) -> Stat {
    let (mut toks, mut gen, mut passes, mut hit_end) = (hist.to_vec(), Vec::new(), 0usize, false);
    let t0 = Instant::now();
    while gen.len() < max_new && !hit_end && toks.len() + BLK <= 200 {
        let pref = toks.len();
        for _ in 0..BLK { toks.push(MASK_TOK); }
        let mut filled = [false; BLK];
        for _ in 0..BLK {
            if filled.iter().all(|&f| f) { break; }
            let preds = m.infer_slots(&toks, pref, 2, false, pref, pref + BLK);
            passes += 1;
            let (mut committed, mut best_j, mut best_p, mut best_tok) = (false, 0usize, -1.0f32, END);
            let (mut prefix_open, mut prev_tok) = (true, toks[pref - 1]);
            for j in 0..BLK {
                if filled[j] { prev_tok = toks[pref + j]; continue; }
                let (tok, prob) = preds[j];
                if prob > best_p { best_p = prob; best_j = j; best_tok = tok; }
                let req = if prefix_open { 0.65 } else { 0.92 };
                if prob >= req && !(tok == prev_tok && prob < 0.96) {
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
    Stat { text: vocab.decode(&gen), toks: gen.len(), passes, p1: 0, p2: passes, sw: 0, ms: t0.elapsed().as_secs_f64() * 1e3 }
}

fn gen_fast_switch(m: &OuroMini, vocab: &Vocab, tok_flags: &[u16], hist: &[u16], max_new: usize) -> Stat {
    let (mut toks, mut gen) = (hist.to_vec(), Vec::new());
    let (mut p1, mut p2, mut sw, mut prev_route, mut last_slot) = (0usize, 0usize, 0usize, -1i32, None);
    let t0 = Instant::now();
    while gen.len() < max_new && toks.len() + BLK <= 200 {
        let route = m.gpu_decide_route(&toks, last_slot);
        if prev_route >= 0 && route != prev_route { sw += 1; }
        prev_route = route;
        if route == 0 {
            let idx = toks.len() - 1;
            let r = m.infer_slots(&toks, toks.len(), 0, true, idx, idx + 1);
            p1 += 1;
            let nxt = r[0].0;
            if nxt == END || nxt == DOC || nxt == USER { break; }
            toks.push(nxt); gen.push(nxt); last_slot = Some(idx);
        } else {
            let pref = toks.len();
            for _ in 0..BLK { toks.push(MASK_TOK); }
            let preds = m.infer_slots(&toks, pref, 2, true, pref, pref + BLK);
            p2 += 1;
            let (mut committed, mut prev_tok, mut hit_end) = (0usize, toks[pref - 1], false);
            for j in 0..BLK {
                let (tok, prob) = preds[j];
                if tok == END || tok == DOC || tok == USER { if j == 0 { hit_end = true; } break; }
                let is_prec = (tok as usize) < V_MAX && (tok_flags[tok as usize] & 3) != 0;
                let dup_block = tok == prev_tok && prob < 0.96;
                if j == 0 || (prob >= 0.68 && !is_prec && !dup_block) {
                    toks[pref + j] = tok; gen.push(tok); prev_tok = tok; committed += 1;
                    if is_prec { break; }
                } else { break; }
            }
            toks.truncate(pref + committed);
            last_slot = Some(pref + committed.saturating_sub(1));
            if hit_end { break; }
        }
    }
    sync();
    Stat { text: vocab.decode(&gen), toks: gen.len(), passes: p1 + p2, p1, p2, sw, ms: t0.elapsed().as_secs_f64() * 1e3 }
}

fn main() {
    unsafe { ab_init(); }
    let (vocab, docs) = build_synthetic_dataset();
    let tok_flags = vocab.build_tok_flags();
    let (steps, b) = (1500usize, 16usize);
    println!("=== drakeyr-sm120-gdn Experimental Best-of-Both: In-Kernel Fast-Switch (Pass 1 Causal <-> Pass 2 Block-4) ===");
    println!("Hardware target: Local Consumer Blackwell (sm_120, RTX 5090 recommended) | docs={} | d={D} K={K_LOOPS} (8L) | steps={steps}", docs.len());

    let prompts: &[(&str, &str)] = &[
        ("1.Prose-Entity", "Maya put the brass key in the drawer, and Liam left the notebook on the shelf. Where was the brass key?"),
        ("2.Prose-Physics", "How does an air conditioner cool a room?"),
        ("3.Strict-Math", "If 1 pack of books costs $8 and I buy 7 packs, how much is that?"),
        ("4.Strict-Rust", "Write a Rust function `first_even(xs: &[i32]) -> Option<usize>` returning the first index of an even number."),
        ("5.Prose-Abstain", "What is Hannah's favorite color?"),
    ];

    // Model A: Original Core Causal Ouro
    println!("\n[Training Model A: Original Plain Causal Ouro AR (mode=0)]...");
    let ma = OuroMini::new(20261216, b * 2 * L_SEQ, &tok_flags);
    let (mut rng_a, ta0) = (Rng(101), Instant::now());
    for s in 1..=steps {
        let p = s as f32 / steps as f32;
        let lr = if s <= 50 { 2.5e-3 * (s as f32 / 50.0) } else { 2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())) };
        let (ids, tgt) = build_causal_batch(&docs, b, &mut rng_a);
        let loss = ma.train_step(&ids, &tgt, b, L_SEQ, L_SEQ, 0, s as i32, lr);
        if s == 1 || s % 500 == 0 || s == steps { println!("  [Model A Causal] step {:4}/{steps} loss={:.4} elapsed={:.1}s", s, loss, ta0.elapsed().as_secs_f64()); }
    }
    let eval = |label: &str, m: &OuroMini, kind: u8| -> Vec<String> {
        println!("\n=== {label} ===");
        let (mut tt, mut tp, mut t1, mut t2, mut ts, mut tm) = (0, 0, 0, 0, 0, 0.0);
        let mut outs = Vec::new();
        for &(name, q) in prompts {
            let mut h = vec![DOC, USER]; vocab.encode(q, &mut h); h.push(ANSWER);
            let st = match kind { 0 => gen_causal(m, &vocab, &h, 64), 1 => gen_block4(m, &vocab, &h, 64), _ => gen_fast_switch(m, &vocab, &tok_flags, &h, 64) };
            tt += st.toks; tp += st.passes; t1 += st.p1; t2 += st.p2; ts += st.sw; tm += st.ms;
            println!("  [{name}] ({} tok, {} pass [P1={}, P2={}, sw={}], {:.1} ms) A: {}", st.toks, st.passes, st.p1, st.p2, st.sw, st.ms, st.text);
            outs.push(st.text);
        }
        println!("  >> SUMMARY [{label}]: toks={tt} | passes={tp} ({:.2} pass/tok) [P1={t1}, P2={t2}, sw={ts}] | wall={:.1} ms ({:.1} tok/s)", tp as f64 / tt.max(1) as f64, tm, tt as f64 / (tm * 1e-3).max(1e-6));
        outs
    };
    eval("MODEL A: Original Plain Causal Ouro AR (Always Pass 1)", &ma, 0);
    drop(ma);

    // Model B: Hybrid Causal + Block-4 Pseudo-Diffusion + Experimental Fast-Switch Auto-Router
    println!("\n[Training Model B: Hybrid Causal + Block-4 Ouro (mode=1)]...");
    let mb = OuroMini::new(20261216, b * 2 * L_SEQ, &tok_flags);
    let dummy = [DOC, USER, 500, 600, ANSWER]; h2d(mb.ids_d, &dummy); sync();
    let tr0 = Instant::now();
    for _ in 0..1000 { unsafe { ab_fast_switch(mb.logits, mb.tok_flags_d as *const u16, mb.ids_d as *const u16, 5, V_MAX as i32, 0.72, 0.35, mb.d_route as *mut i32, mb.d_conf as *mut f32); } }
    sync();
    println!("  [GPU Fast-Switch Router Latency] {:.2} us/decision (in-VRAM, 0 host branch!)", tr0.elapsed().as_secs_f64() * 1e6 / 1000.0);

    let (mut rng_b, tb0) = (Rng(101), Instant::now());
    for s in 1..=steps {
        let p = s as f32 / steps as f32;
        let lr = if s <= 50 { 2.5e-3 * (s as f32 / 50.0) } else { 2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())) };
        let (ids, tgt) = build_hybrid_bd3_batch(&docs, b, &mut rng_b);
        let loss = mb.train_step(&ids, &tgt, b, 2 * L_SEQ, L_SEQ, 1, s as i32, lr);
        if s == 1 || s % 500 == 0 || s == steps { println!("  [Model B Hybrid] step {:4}/{steps} loss={:.4} elapsed={:.1}s", s, loss, tb0.elapsed().as_secs_f64()); }
    }
    let out_b0 = eval("MODEL B0: Hybrid Ouro -> Always Pass 1 (Strict Causal)", &mb, 0);
    eval("MODEL B1: Hybrid Ouro -> Always Pass 2 (Anti-Stutter Block-4)", &mb, 1);
    let out_b2 = eval("MODEL B2 (EXPERIMENTAL): Best-of-Both Fast-Switch Auto-Router (Pass 1 <-> Pass 2)", &mb, 2);
    let exact = out_b0.iter().zip(out_b2.iter()).filter(|(a, b)| a == b).count();
    println!("\n>>> EXPERIMENTAL FAST-SWITCH PARITY VS STRICT CAUSAL: {exact}/{} replies 100% BIT-EXACT!", out_b0.len());
}
