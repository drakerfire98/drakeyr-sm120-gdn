use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::{Mutex, OnceLock};

#[repr(C)]
struct AbiNvEnc {
    _priv: [u8; 0],
}

#[repr(C)]
struct AbiNvDec {
    _priv: [u8; 0],
}

type AbiAppendFn = extern "C" fn(ctx: *mut c_void, data: *const u8, len: usize) -> c_int;

extern "C" {
    fn abi_load_libs() -> c_int;
    fn abi_get_current_ctx(out_ctx: *mut *mut c_void) -> c_int;
    fn abi_nvenc_open(
        cu_ctx: *mut c_void,
        w: u32,
        h: u32,
        lossless: c_int,
        qp: c_int,
        out_s: *mut *mut AbiNvEnc,
    ) -> c_int;
    fn abi_nvenc_encode_frames_gpu(
        s: *mut AbiNvEnc,
        src_dev: u64,
        n_frames: u32,
        stream: u64,
        cb_ctx: *mut c_void,
        cb: AbiAppendFn,
    ) -> c_int;
    fn abi_nvenc_encode_frames_host(
        s: *mut AbiNvEnc,
        src_host: *const u8,
        n_frames: u32,
        cb_ctx: *mut c_void,
        cb: AbiAppendFn,
    ) -> c_int;
    fn abi_nvenc_close(s: *mut AbiNvEnc);
    fn abi_nvdec_open(
        cu_ctx: *mut c_void,
        w: u32,
        h: u32,
        out_s: *mut *mut AbiNvDec,
    ) -> c_int;
    fn abi_nvdec_decode_to_gpu(
        s: *mut AbiNvDec,
        bs: *const u8,
        bs_len: usize,
        dst_dev: u64,
        max_frames: u32,
        stream: u64,
        out_frames: *mut u32,
    ) -> c_int;
    fn abi_nvdec_decode_to_host(
        s: *mut AbiNvDec,
        bs: *const u8,
        bs_len: usize,
        dst_host: *mut u8,
        max_frames: u32,
        out_frames: *mut u32,
    ) -> c_int;
    fn abi_nvdec_close(s: *mut AbiNvDec);
}

#[derive(Hash, Eq, PartialEq, Clone, Copy)]
struct EncKey {
    ctx: usize,
    w: u32,
    h: u32,
    lossless: i32,
    qp: i32,
}

#[derive(Hash, Eq, PartialEq, Clone, Copy)]
struct DecKey {
    ctx: usize,
    w: u32,
    h: u32,
}

struct EncHandle(*mut AbiNvEnc);
unsafe impl Send for EncHandle {}
impl Drop for EncHandle {
    fn drop(&mut self) {
        unsafe {
            abi_nvenc_close(self.0);
        }
    }
}

struct DecHandle(*mut AbiNvDec);
unsafe impl Send for DecHandle {}
impl Drop for DecHandle {
    fn drop(&mut self) {
        unsafe {
            abi_nvdec_close(self.0);
        }
    }
}

const MAX_ENC_SESSIONS: usize = 3;
const MAX_DEC_SESSIONS: usize = 4;

#[derive(Default)]
struct CodecPool {
    tick: u64,
    encs: HashMap<EncKey, (u64, EncHandle)>,
    decs: HashMap<DecKey, (u64, DecHandle)>,
}

static POOL: OnceLock<Mutex<CodecPool>> = OnceLock::new();

fn pool() -> &'static Mutex<CodecPool> {
    POOL.get_or_init(|| Mutex::new(CodecPool::default()))
}

extern "C" fn vec_append_cb(ctx: *mut c_void, data: *const u8, len: usize) -> c_int {
    if ctx.is_null() || (data.is_null() && len > 0) {
        return -1;
    }
    let buf = unsafe { &mut *(ctx as *mut Vec<u8>) };
    if len > 0 {
        buf.extend_from_slice(unsafe { std::slice::from_raw_parts(data, len) });
    }
    0
}

#[no_mangle]
pub extern "C" fn drakeyr_nvcodec_available() -> c_int {
    let _g = pool().lock().unwrap();
    if unsafe { abi_load_libs() } == 0 {
        1
    } else {
        0
    }
}

#[no_mangle]
pub extern "C" fn drakeyr_nvcodec_encode_gpu(
    src_dev_ptr: u64,
    width: u32,
    height: u32,
    n_frames: u32,
    lossless: c_int,
    qp: c_int,
    cu_stream: u64,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> c_int {
    if out_ptr.is_null() || out_len.is_null() || n_frames == 0 {
        return -100;
    }
    let mut guard = pool().lock().unwrap();
    let mut cu_ctx: *mut c_void = ptr::null_mut();
    let rc_ctx = unsafe { abi_get_current_ctx(&mut cu_ctx) };
    if rc_ctx != 0 {
        return rc_ctx;
    }

    let key = EncKey {
        ctx: cu_ctx as usize,
        w: width,
        h: height,
        lossless: if lossless != 0 { 1 } else { 0 },
        qp,
    };
    guard.tick += 1;
    let now = guard.tick;
    if !guard.encs.contains_key(&key) {
        while guard.encs.len() >= MAX_ENC_SESSIONS {
            if let Some(&old_k) = guard.encs.iter().min_by_key(|(_, (t, _))| *t).map(|(k, _)| k) {
                guard.encs.remove(&old_k);
            } else {
                break;
            }
        }
        let mut h: *mut AbiNvEnc = ptr::null_mut();
        let rc = unsafe { abi_nvenc_open(cu_ctx, width, height, key.lossless, qp, &mut h) };
        if rc != 0 {
            return rc;
        }
        guard.encs.insert(key, (now, EncHandle(h)));
    }
    let handle = {
        let entry = guard.encs.get_mut(&key).unwrap();
        entry.0 = now;
        entry.1 .0
    };

    let mut out_vec =
        Vec::<u8>::with_capacity((width as usize * height as usize * n_frames as usize) / 2);
    let rc = unsafe {
        abi_nvenc_encode_frames_gpu(
            handle,
            src_dev_ptr,
            n_frames,
            cu_stream,
            (&mut out_vec as *mut Vec<u8>) as *mut c_void,
            vec_append_cb,
        )
    };
    if rc != 0 {
        return rc;
    }

    let boxed = out_vec.into_boxed_slice();
    let len = boxed.len();
    let raw = Box::into_raw(boxed) as *mut u8;
    unsafe {
        *out_ptr = raw;
        *out_len = len;
    }
    0
}

#[no_mangle]
pub extern "C" fn drakeyr_nvcodec_decode_gpu(
    bs_ptr: *const u8,
    bs_len: usize,
    width: u32,
    height: u32,
    dst_dev_ptr: u64,
    max_frames: u32,
    cu_stream: u64,
    out_frames: *mut u32,
) -> c_int {
    if bs_ptr.is_null() || bs_len == 0 || out_frames.is_null() || max_frames == 0 {
        return -101;
    }
    let mut guard = pool().lock().unwrap();
    let mut cu_ctx: *mut c_void = ptr::null_mut();
    let rc_ctx = unsafe { abi_get_current_ctx(&mut cu_ctx) };
    if rc_ctx != 0 {
        return rc_ctx;
    }

    let key = DecKey {
        ctx: cu_ctx as usize,
        w: width,
        h: height,
    };
    guard.tick += 1;
    let now = guard.tick;
    if !guard.decs.contains_key(&key) {
        while guard.decs.len() >= MAX_DEC_SESSIONS {
            if let Some(&old_k) = guard.decs.iter().min_by_key(|(_, (t, _))| *t).map(|(k, _)| k) {
                guard.decs.remove(&old_k);
            } else {
                break;
            }
        }
        let mut h: *mut AbiNvDec = ptr::null_mut();
        let rc = unsafe { abi_nvdec_open(cu_ctx, width, height, &mut h) };
        if rc != 0 {
            return rc;
        }
        guard.decs.insert(key, (now, DecHandle(h)));
    }
    let handle = {
        let entry = guard.decs.get_mut(&key).unwrap();
        entry.0 = now;
        entry.1 .0
    };
    unsafe {
        abi_nvdec_decode_to_gpu(
            handle,
            bs_ptr,
            bs_len,
            dst_dev_ptr,
            max_frames,
            cu_stream,
            out_frames,
        )
    }
}

#[no_mangle]
pub extern "C" fn drakeyr_nvcodec_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
        }
    }
}

#[no_mangle]
pub extern "C" fn drakeyr_nvcodec_encode_host_yuv444(
    src_host: *const u8,
    width: u32,
    height: u32,
    n_frames: u32,
    lossless: c_int,
    qp: c_int,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> c_int {
    if src_host.is_null() || out_ptr.is_null() || out_len.is_null() || n_frames == 0 {
        return -100;
    }
    let mut guard = pool().lock().unwrap();
    let mut cu_ctx: *mut c_void = ptr::null_mut();
    let rc_ctx = unsafe { abi_get_current_ctx(&mut cu_ctx) };
    if rc_ctx != 0 {
        return rc_ctx;
    }
    let key = EncKey {
        ctx: cu_ctx as usize,
        w: width,
        h: height,
        lossless: if lossless != 0 { 1 } else { 0 },
        qp,
    };
    guard.tick += 1;
    let now = guard.tick;
    if !guard.encs.contains_key(&key) {
        while guard.encs.len() >= MAX_ENC_SESSIONS {
            if let Some(&old_k) = guard.encs.iter().min_by_key(|(_, (t, _))| *t).map(|(k, _)| k) {
                guard.encs.remove(&old_k);
            } else {
                break;
            }
        }
        let mut h: *mut AbiNvEnc = ptr::null_mut();
        let rc = unsafe { abi_nvenc_open(cu_ctx, width, height, key.lossless, qp, &mut h) };
        if rc != 0 {
            return rc;
        }
        guard.encs.insert(key, (now, EncHandle(h)));
    }
    let handle = {
        let entry = guard.encs.get_mut(&key).unwrap();
        entry.0 = now;
        entry.1 .0
    };
    let mut out_vec =
        Vec::<u8>::with_capacity((width as usize * height as usize * n_frames as usize) / 2);
    let rc = unsafe {
        abi_nvenc_encode_frames_host(
            handle,
            src_host,
            n_frames,
            (&mut out_vec as *mut Vec<u8>) as *mut c_void,
            vec_append_cb,
        )
    };
    if rc != 0 {
        return rc;
    }
    let boxed = out_vec.into_boxed_slice();
    let len = boxed.len();
    let raw = Box::into_raw(boxed) as *mut u8;
    unsafe {
        *out_ptr = raw;
        *out_len = len;
    }
    0
}

#[no_mangle]
pub extern "C" fn drakeyr_nvcodec_decode_host_yuv444(
    bs_ptr: *const u8,
    bs_len: usize,
    width: u32,
    height: u32,
    dst_host: *mut u8,
    max_frames: u32,
    out_frames: *mut u32,
) -> c_int {
    if bs_ptr.is_null() || bs_len == 0 || dst_host.is_null() || out_frames.is_null() || max_frames == 0 {
        return -101;
    }
    let mut guard = pool().lock().unwrap();
    let mut cu_ctx: *mut c_void = ptr::null_mut();
    let rc_ctx = unsafe { abi_get_current_ctx(&mut cu_ctx) };
    if rc_ctx != 0 {
        return rc_ctx;
    }
    let key = DecKey {
        ctx: cu_ctx as usize,
        w: width,
        h: height,
    };
    guard.tick += 1;
    let now = guard.tick;
    if !guard.decs.contains_key(&key) {
        while guard.decs.len() >= MAX_DEC_SESSIONS {
            if let Some(&old_k) = guard.decs.iter().min_by_key(|(_, (t, _))| *t).map(|(k, _)| k) {
                guard.decs.remove(&old_k);
            } else {
                break;
            }
        }
        let mut h: *mut AbiNvDec = ptr::null_mut();
        let rc = unsafe { abi_nvdec_open(cu_ctx, width, height, &mut h) };
        if rc != 0 {
            return rc;
        }
        guard.decs.insert(key, (now, DecHandle(h)));
    }
    let handle = {
        let entry = guard.decs.get_mut(&key).unwrap();
        entry.0 = now;
        entry.1 .0
    };
    unsafe { abi_nvdec_decode_to_host(handle, bs_ptr, bs_len, dst_host, max_frames, out_frames) }
}

#[no_mangle]
pub extern "C" fn drakeyr_nvcodec_reset_pool() {
    let mut guard = pool().lock().unwrap();
    guard.encs.clear();
    guard.decs.clear();
}
