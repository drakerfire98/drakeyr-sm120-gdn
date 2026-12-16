//! Zero-dependency raw FFI bindings to `drakeyr_sm120` (Gated DeltaNet D=128 CUDA kernel).
//!
//! Link against the compiled `drakeyr_sm120.lib` (Windows) or `libdrakeyr_sm120.so` (Linux)
//! by setting `RUSTFLAGS="-L native=/path/to/build"`.

use std::ffi::{c_float, c_int, c_void};

#[link(name = "drakeyr_sm120")]
extern "C" {
    /// Forward Gated DeltaNet pass (`D_HEAD = 128`, 16-step state checkpointing).
    /// Returns `0` (`cudaSuccess`) on success or a CUDA error code.
    pub fn drakeyr_gdn_fwd_f32(
        q: *const c_float,
        k: *const c_float,
        v: *const c_float,
        g: *const c_float,
        beta: *const c_float,
        y_out: *mut c_float,
        r_out: *mut c_float,
        delta_out: *mut c_float,
        s_ckpt: *mut c_float,
        b: c_int,
        t: c_int,
        h: c_int,
        save_ckpt: c_int,
        stream: *mut c_void,
    ) -> c_int;

    /// Exact FP32 backward Gated DeltaNet pass with adaptive reverse/recompute guard (`prod_dec >= 0.05`).
    pub fn drakeyr_gdn_bwd_f32(
        q: *const c_float,
        k: *const c_float,
        g: *const c_float,
        beta: *const c_float,
        r_in: *const c_float,
        delta_in: *const c_float,
        s_ckpt: *const c_float,
        dy: *const c_float,
        dq: *mut c_float,
        dk: *mut c_float,
        dv: *mut c_float,
        dg: *mut c_float,
        dbeta: *mut c_float,
        b: c_int,
        t: c_int,
        h: c_int,
        stream: *mut c_void,
    ) -> c_int;

    /// In-place bit-exact BF16 ULP dead-zone mask on FP32 update vector `dw`.
    pub fn drakeyr_ulp_mask_bf16(
        w0_bf16: *const u16,
        dw: *mut c_float,
        ulp_thresh: c_float,
        n: i64,
        stream: *mut c_void,
    ) -> c_int;
}

/// Zero-dependency raw FFI bindings to `drakeyr_sm120_v2` (Chunked WY C=64, fused Norm-SiLU-Gate, online BF16 CE).
pub mod v2 {
    use std::ffi::{c_float, c_int, c_void};

    #[link(name = "drakeyr_sm120_v2")]
    extern "C" {
        pub fn drakeyr_v2_wy_prep(
            q_ptr: *const c_void,
            k_ptr: *const c_void,
            v_ptr: *const c_void,
            g_in: *const c_float,
            beta_in: *const c_float,
            reset_m: *const u8,
            q_c: *mut c_float,
            k_c: *mut c_float,
            v_c: *mut c_float,
            k_tilde: *mut c_float,
            v_tilde: *mut c_float,
            q_dec: *mut c_float,
            k_end: *mut c_float,
            gamma_out: *mut c_float,
            g_end_out: *mut c_float,
            beta_c_out: *mut c_float,
            b: c_int,
            t: c_int,
            h_qk: c_int,
            h_v: c_int,
            d: c_int,
            n_c: c_int,
            tile_gqa: c_int,
            is_bf16: c_int,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_tril_inv(
            kk: *const c_float,
            qk: *const c_float,
            gamma_in: *const c_float,
            beta_c: *const c_float,
            l_inv_out: *mut c_float,
            m_out: *mut c_float,
            total_chunks: c_int,
            scale: c_float,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_unpack_fwd(
            y_c: *const c_float,
            y_out: *mut c_void,
            b: c_int,
            t: c_int,
            h_v: c_int,
            d: c_int,
            n_c: c_int,
            is_bf16: c_int,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_pack_dy(
            dy_in: *const c_void,
            dy_c: *mut c_float,
            b: c_int,
            t: c_int,
            h_v: c_int,
            d: c_int,
            n_c: c_int,
            is_bf16: c_int,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_bwd_reduce(
            da: *const c_float,
            dm: *const c_float,
            kk: *const c_float,
            qk: *const c_float,
            gamma_in: *const c_float,
            beta_c: *const c_float,
            reset_m: *const u8,
            dg_end_s: *const c_float,
            dg_qdec: *const c_float,
            dg_ktil: *const c_float,
            dg_kend: *const c_float,
            db_vec: *const c_float,
            pm_out: *mut c_float,
            pa_out: *mut c_float,
            dg_out: *mut c_float,
            dbeta_out: *mut c_float,
            b: c_int,
            t: c_int,
            h_v: c_int,
            n_c: c_int,
            scale: c_float,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_scatter_bwd(
            dq_c: *const c_float,
            dk_c: *const c_float,
            dv_c: *const c_float,
            dq_out: *mut c_void,
            dk_out: *mut c_void,
            dv_out: *mut c_void,
            b: c_int,
            t: c_int,
            h_qk: c_int,
            h_v: c_int,
            d: c_int,
            n_c: c_int,
            tile_gqa: c_int,
            is_bf16: c_int,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_norm_silu_gate_fwd(
            y: *const c_void,
            z: *const c_void,
            w: *const c_float,
            out: *mut c_void,
            rstd_out: *mut c_float,
            n: c_int,
            eps: c_float,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_norm_silu_gate_bwd(
            y: *const c_void,
            z: *const c_void,
            w: *const c_float,
            rstd_in: *const c_float,
            dout: *const c_void,
            dy_out: *mut c_void,
            dz_out: *mut c_void,
            dw_out: *mut c_float,
            n: c_int,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_online_ce_inplace_bf16(
            logits_bf16: *mut c_void,
            targets: *const i64,
            losses_out: *mut c_float,
            n: c_int,
            v: c_int,
            grad_scale: c_float,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_rmsnorm_fwd(
            x: *const c_void,
            w: *const c_float,
            out: *mut c_void,
            rstd_out: *mut c_float,
            n: c_int,
            d: c_int,
            eps: c_float,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_rmsnorm_bwd(
            x: *const c_void,
            w: *const c_float,
            rstd_in: *const c_float,
            dout: *const c_void,
            dx_out: *mut c_void,
            dw_out: *mut c_float,
            n: c_int,
            d: c_int,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_swiglu_fwd(
            gate: *const c_void,
            up: *const c_void,
            out: *mut c_void,
            n: i64,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_swiglu_bwd(
            gate: *const c_void,
            up: *const c_void,
            dout: *const c_void,
            dgate: *mut c_void,
            dup: *mut c_void,
            n: i64,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_conv4_silu_l2norm_fwd(
            qkv: *const c_void,
            w: *const c_float,
            q_out: *mut c_void,
            k_out: *mut c_void,
            v_out: *mut c_void,
            rstd_out: *mut c_float,
            b: c_int,
            t: c_int,
            h_qk: c_int,
            h_v: c_int,
            eps: c_float,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_conv4_silu_l2norm_bwd(
            qkv: *const c_void,
            w: *const c_float,
            rstd_in: *const c_float,
            dq: *const c_void,
            dk: *const c_void,
            dv: *const c_void,
            du_scratch: *mut c_float,
            dqkv_out: *mut c_void,
            dw_out: *mut c_float,
            b: c_int,
            t: c_int,
            h_qk: c_int,
            h_v: c_int,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_quant_fp8_e4m3(
            x_bf16: *const c_void,
            out_fp8: *mut c_void,
            scale_out: *mut c_float,
            n: i64,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_trig_cone_sparse_attn(
            q_rot: *const c_void,
            k_pre: *const c_void,
            v_cache: *const c_void,
            cos_tok: *const c_void,
            sin_tok: *const c_void,
            blk_mask: *const u8,
            out: *mut c_void,
            b: c_int,
            h: c_int,
            h_kv: c_int,
            t_k: c_int,
            blk_size: c_int,
            n_blk: c_int,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_adamw_bf16_state(
            w_bf16: *mut c_void,
            w_master: *mut c_float,
            grad_bf16: *const c_void,
            m_bf16: *mut c_void,
            v_bf16: *mut c_void,
            n: i64,
            lr: c_float,
            wd: c_float,
            beta1: c_float,
            beta2: c_float,
            inv_bc1: c_float,
            inv_bc2: c_float,
            eps: c_float,
            grad_scale: c_float,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_region_sparse_ffn_fwd(
            x: *const c_void,
            w_gate: *const c_void,
            w_up: *const c_void,
            w_down_t: *const c_void,
            sel_regions: *const i32,
            out_f32: *mut c_float,
            k: c_int,
            r: c_int,
            stream: *mut c_void,
        ) -> c_int;

        pub fn drakeyr_v2_region_sparse_ffn_b6_fwd(
            x6: *const c_void,
            w_gate: *const c_void,
            w_up: *const c_void,
            w_down: *const c_void,
            sel_regions: *const i32,
            act6_scratch: *mut c_float,
            out6_bf16: *mut c_void,
            k: c_int,
            r: c_int,
            m: c_int,
            stream: *mut c_void,
        ) -> c_int;
    }
}
