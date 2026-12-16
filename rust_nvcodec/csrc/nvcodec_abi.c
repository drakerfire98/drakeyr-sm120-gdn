#define _CRT_SECURE_NO_WARNINGS
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FFNV_LOG_FUNC(logctx, msg, ...) ((void)0)
#define FFNV_DEBUG_LOG_FUNC(logctx, msg, ...) ((void)0)
#include "dynlink_loader.h"

static CudaFunctions  *g_cuda   = NULL;
static CuvidFunctions *g_cuvid  = NULL;
static NvencFunctions *g_nvenc  = NULL;
static CUcontext       g_defctx = NULL;
static int             g_loaded = 0;

int abi_load_libs(void) {
    if (g_loaded) return 0;
    if (cuda_load_functions(&g_cuda, NULL) != 0) return -1;
    if (nvenc_load_functions(&g_nvenc, NULL) != 0) return -2;
    if (cuvid_load_functions(&g_cuvid, NULL) != 0) return -3;
    g_loaded = 1;
    return 0;
}

int abi_get_current_ctx(void **out_ctx) {
    if (!g_loaded && abi_load_libs() != 0) return -1;
    CUcontext ctx = NULL;
    if (g_cuda->cuCtxGetCurrent(&ctx) == CUDA_SUCCESS && ctx != NULL) {
        if (!g_defctx) g_defctx = ctx;
        *out_ctx = (void *)ctx;
        return 0;
    }
    if (g_defctx == NULL) {
        if (g_cuda->cuInit(0) != CUDA_SUCCESS) return -10;
        CUdevice dev = 0;
        if (g_cuda->cuDeviceGet(&dev, 0) != CUDA_SUCCESS) return -10;
        if (g_cuda->cuDevicePrimaryCtxRetain(&g_defctx, dev) != CUDA_SUCCESS) return -10;
    }
    *out_ctx = (void *)g_defctx;
    return 0;
}

/* ==================== PERSISTENT NVENC SESSION ==================== */
typedef struct AbiNvEnc {
    NV_ENCODE_API_FUNCTION_LIST api;
    void                       *encoder;
    CUcontext                   cu_ctx;
    uint32_t                    width;
    uint32_t                    height;
    CUdeviceptr                 staging_dev;
    size_t                      staging_pitch;
    NV_ENC_REGISTERED_PTR       reg_ptr;
    NV_ENC_OUTPUT_PTR           bs_buf;
    uint32_t                    frame_counter;
} AbiNvEnc;

typedef int (*AbiAppendFn)(void *ctx, const uint8_t *data, size_t len);

void abi_nvenc_close(AbiNvEnc *s) {
    if (!s) return;
    CUcontext prev = NULL;
    int pushed = (s->cu_ctx && g_cuda && g_cuda->cuCtxPushCurrent(s->cu_ctx) == CUDA_SUCCESS);
    if (s->encoder) {
        if (s->bs_buf) s->api.nvEncDestroyBitstreamBuffer(s->encoder, s->bs_buf);
        if (s->reg_ptr) s->api.nvEncUnregisterResource(s->encoder, s->reg_ptr);
        s->api.nvEncDestroyEncoder(s->encoder);
    }
    if (s->staging_dev && g_cuda) g_cuda->cuMemFree(s->staging_dev);
    if (pushed) g_cuda->cuCtxPopCurrent(&prev);
    free(s);
}

int abi_nvenc_open(void *cu_ctx_v, uint32_t width, uint32_t height, int lossless, int qp, AbiNvEnc **out_s) {
    if (!g_loaded && abi_load_libs() != 0) return -1;
    AbiNvEnc *s = (AbiNvEnc *)calloc(1, sizeof(AbiNvEnc));
    if (!s) return -2;
    s->cu_ctx = (CUcontext)cu_ctx_v;
    s->width = width;
    s->height = height;

    CUcontext prev = NULL;
    if (g_cuda->cuCtxPushCurrent(s->cu_ctx) != CUDA_SUCCESS) { free(s); return -10; }

    s->api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    if (g_nvenc->NvEncodeAPICreateInstance(&s->api) != NV_ENC_SUCCESS) {
        g_cuda->cuCtxPopCurrent(&prev);
        abi_nvenc_close(s);
        return -11;
    }

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open_p;
    memset(&open_p, 0, sizeof(open_p));
    open_p.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    open_p.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    open_p.device = cu_ctx_v;
    open_p.apiVersion = NVENCAPI_VERSION;
    if (s->api.nvEncOpenEncodeSessionEx(&open_p, &s->encoder) != NV_ENC_SUCCESS) {
        g_cuda->cuCtxPopCurrent(&prev);
        abi_nvenc_close(s);
        return -12;
    }

    NV_ENC_TUNING_INFO tuning = lossless ? NV_ENC_TUNING_INFO_LOSSLESS : NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
    NV_ENC_PRESET_CONFIG preset_cfg;
    memset(&preset_cfg, 0, sizeof(preset_cfg));
    preset_cfg.version = NV_ENC_PRESET_CONFIG_VER;
    preset_cfg.presetCfg.version = NV_ENC_CONFIG_VER;
    if (s->api.nvEncGetEncodePresetConfigEx(
            s->encoder, NV_ENC_CODEC_HEVC_GUID, NV_ENC_PRESET_P1_GUID, tuning, &preset_cfg) != NV_ENC_SUCCESS) {
        g_cuda->cuCtxPopCurrent(&prev);
        abi_nvenc_close(s);
        return -13;
    }

    NV_ENC_CONFIG cfg = preset_cfg.presetCfg;
    cfg.version = NV_ENC_CONFIG_VER;
    cfg.profileGUID = NV_ENC_HEVC_PROFILE_FREXT_GUID;
    cfg.gopLength = 250;
    cfg.frameIntervalP = 1;
    cfg.frameFieldMode = NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME;
    cfg.rcParams.zeroReorderDelay = 1;
    cfg.rcParams.enableLookahead = 0;
    if (!lossless) {
        cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CONSTQP;
        cfg.rcParams.constQP.qpIntra = (uint32_t)qp;
        cfg.rcParams.constQP.qpInterP = (uint32_t)qp;
        cfg.rcParams.constQP.qpInterB = (uint32_t)qp;
    }
    cfg.encodeCodecConfig.hevcConfig.chromaFormatIDC = 3;
    cfg.encodeCodecConfig.hevcConfig.inputBitDepth = NV_ENC_BIT_DEPTH_8;
    cfg.encodeCodecConfig.hevcConfig.outputBitDepth = NV_ENC_BIT_DEPTH_8;
    cfg.encodeCodecConfig.hevcConfig.repeatSPSPPS = 1;
    cfg.encodeCodecConfig.hevcConfig.idrPeriod = 250;

    NV_ENC_INITIALIZE_PARAMS init_p;
    memset(&init_p, 0, sizeof(init_p));
    init_p.version = NV_ENC_INITIALIZE_PARAMS_VER;
    init_p.encodeGUID = NV_ENC_CODEC_HEVC_GUID;
    init_p.presetGUID = NV_ENC_PRESET_P1_GUID;
    init_p.tuningInfo = tuning;
    init_p.encodeWidth = width;
    init_p.encodeHeight = height;
    init_p.darWidth = width;
    init_p.darHeight = height;
    init_p.maxEncodeWidth = width;
    init_p.maxEncodeHeight = height;
    init_p.frameRateNum = 60;
    init_p.frameRateDen = 1;
    init_p.enablePTD = 1;
    init_p.enableEncodeAsync = 0;
    init_p.encodeConfig = &cfg;
    if (s->api.nvEncInitializeEncoder(s->encoder, &init_p) != NV_ENC_SUCCESS) {
        g_cuda->cuCtxPopCurrent(&prev);
        abi_nvenc_close(s);
        return -14;
    }

    if (g_cuda->cuMemAllocPitch(&s->staging_dev, &s->staging_pitch, (size_t)width, (size_t)(3 * height), 16) != CUDA_SUCCESS) {
        g_cuda->cuCtxPopCurrent(&prev);
        abi_nvenc_close(s);
        return -15;
    }

    NV_ENC_REGISTER_RESOURCE reg_p;
    memset(&reg_p, 0, sizeof(reg_p));
    reg_p.version = NV_ENC_REGISTER_RESOURCE_VER;
    reg_p.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    reg_p.width = width;
    reg_p.height = height;
    reg_p.pitch = (uint32_t)s->staging_pitch;
    reg_p.resourceToRegister = (void *)(uintptr_t)s->staging_dev;
    reg_p.bufferFormat = NV_ENC_BUFFER_FORMAT_YUV444;
    reg_p.bufferUsage = NV_ENC_INPUT_IMAGE;
    if (s->api.nvEncRegisterResource(s->encoder, &reg_p) != NV_ENC_SUCCESS) {
        g_cuda->cuCtxPopCurrent(&prev);
        abi_nvenc_close(s);
        return -16;
    }
    s->reg_ptr = reg_p.registeredResource;

    NV_ENC_CREATE_BITSTREAM_BUFFER bs_p;
    memset(&bs_p, 0, sizeof(bs_p));
    bs_p.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    if (s->api.nvEncCreateBitstreamBuffer(s->encoder, &bs_p) != NV_ENC_SUCCESS) {
        g_cuda->cuCtxPopCurrent(&prev);
        abi_nvenc_close(s);
        return -17;
    }
    s->bs_buf = bs_p.bitstreamBuffer;

    g_cuda->cuCtxPopCurrent(&prev);
    *out_s = s;
    return 0;
}

int abi_nvenc_encode_frames_gpu(
    AbiNvEnc *s, uint64_t src_dev_u64, uint32_t n_frames, uint64_t stream_u64,
    void *cb_ctx, AbiAppendFn append_fn
) {
    CUcontext prev = NULL;
    if (g_cuda->cuCtxPushCurrent(s->cu_ctx) != CUDA_SUCCESS) return -20;

    CUstream stream = (CUstream)(uintptr_t)stream_u64;
    size_t frame_bytes = (size_t)3 * (size_t)s->width * (size_t)s->height;
    int rc = 0;

    for (uint32_t i = 0; i < n_frames; ++i) {
        CUDA_MEMCPY2D cp;
        memset(&cp, 0, sizeof(cp));
        cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.srcDevice = (CUdeviceptr)(src_dev_u64 + (uint64_t)i * (uint64_t)frame_bytes);
        cp.srcPitch = (size_t)s->width;
        cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.dstDevice = s->staging_dev;
        cp.dstPitch = s->staging_pitch;
        cp.WidthInBytes = (size_t)s->width;
        cp.Height = (size_t)(3 * s->height);
        if (g_cuda->cuMemcpy2DAsync(&cp, stream) != CUDA_SUCCESS) { rc = -21; break; }
        if (g_cuda->cuStreamSynchronize(stream) != CUDA_SUCCESS) { rc = -22; break; }

        NV_ENC_MAP_INPUT_RESOURCE map_p;
        memset(&map_p, 0, sizeof(map_p));
        map_p.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        map_p.registeredResource = s->reg_ptr;
        if (s->api.nvEncMapInputResource(s->encoder, &map_p) != NV_ENC_SUCCESS) { rc = -23; break; }

        NV_ENC_PIC_PARAMS pic;
        memset(&pic, 0, sizeof(pic));
        pic.version = NV_ENC_PIC_PARAMS_VER;
        pic.inputWidth = s->width;
        pic.inputHeight = s->height;
        pic.inputPitch = (uint32_t)s->staging_pitch;
        pic.inputBuffer = map_p.mappedResource;
        pic.outputBitstream = s->bs_buf;
        pic.bufferFmt = NV_ENC_BUFFER_FORMAT_YUV444;
        pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
        pic.encodePicFlags = (i == 0) ? NV_ENC_PIC_FLAG_FORCEIDR : 0;
        pic.frameIdx = s->frame_counter++;
        NVENCSTATUS enc_st = s->api.nvEncEncodePicture(s->encoder, &pic);
        if (enc_st != NV_ENC_SUCCESS) {
            s->api.nvEncUnmapInputResource(s->encoder, map_p.mappedResource);
            rc = -24;
            break;
        }

        NV_ENC_LOCK_BITSTREAM lck;
        memset(&lck, 0, sizeof(lck));
        lck.version = NV_ENC_LOCK_BITSTREAM_VER;
        lck.outputBitstream = s->bs_buf;
        if (s->api.nvEncLockBitstream(s->encoder, &lck) != NV_ENC_SUCCESS) {
            s->api.nvEncUnmapInputResource(s->encoder, map_p.mappedResource);
            rc = -25;
            break;
        }
        int cb_rc = append_fn(cb_ctx, (const uint8_t *)lck.bitstreamBufferPtr, (size_t)lck.bitstreamSizeInBytes);
        s->api.nvEncUnlockBitstream(s->encoder, s->bs_buf);
        s->api.nvEncUnmapInputResource(s->encoder, map_p.mappedResource);
        if (cb_rc != 0) { rc = -26; break; }
    }

    g_cuda->cuCtxPopCurrent(&prev);
    return rc;
}

int abi_nvenc_encode_frames_host(
    AbiNvEnc *s, const uint8_t *src_host, uint32_t n_frames,
    void *cb_ctx, AbiAppendFn append_fn
) {
    CUcontext prev = NULL;
    if (g_cuda->cuCtxPushCurrent(s->cu_ctx) != CUDA_SUCCESS) return -20;

    size_t frame_bytes = (size_t)3 * (size_t)s->width * (size_t)s->height;
    int rc = 0;

    for (uint32_t i = 0; i < n_frames; ++i) {
        CUDA_MEMCPY2D cp;
        memset(&cp, 0, sizeof(cp));
        cp.srcMemoryType = CU_MEMORYTYPE_HOST;
        cp.srcHost = src_host + (size_t)i * frame_bytes;
        cp.srcPitch = (size_t)s->width;
        cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.dstDevice = s->staging_dev;
        cp.dstPitch = s->staging_pitch;
        cp.WidthInBytes = (size_t)s->width;
        cp.Height = (size_t)(3 * s->height);
        if (g_cuda->cuMemcpy2D(&cp) != CUDA_SUCCESS) { rc = -21; break; }

        NV_ENC_MAP_INPUT_RESOURCE map_p;
        memset(&map_p, 0, sizeof(map_p));
        map_p.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        map_p.registeredResource = s->reg_ptr;
        if (s->api.nvEncMapInputResource(s->encoder, &map_p) != NV_ENC_SUCCESS) { rc = -23; break; }

        NV_ENC_PIC_PARAMS pic;
        memset(&pic, 0, sizeof(pic));
        pic.version = NV_ENC_PIC_PARAMS_VER;
        pic.inputWidth = s->width;
        pic.inputHeight = s->height;
        pic.inputPitch = (uint32_t)s->staging_pitch;
        pic.inputBuffer = map_p.mappedResource;
        pic.outputBitstream = s->bs_buf;
        pic.bufferFmt = NV_ENC_BUFFER_FORMAT_YUV444;
        pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
        pic.encodePicFlags = (i == 0) ? NV_ENC_PIC_FLAG_FORCEIDR : 0;
        pic.frameIdx = s->frame_counter++;
        NVENCSTATUS enc_st = s->api.nvEncEncodePicture(s->encoder, &pic);
        if (enc_st != NV_ENC_SUCCESS) {
            s->api.nvEncUnmapInputResource(s->encoder, map_p.mappedResource);
            rc = -24;
            break;
        }

        NV_ENC_LOCK_BITSTREAM lck;
        memset(&lck, 0, sizeof(lck));
        lck.version = NV_ENC_LOCK_BITSTREAM_VER;
        lck.outputBitstream = s->bs_buf;
        if (s->api.nvEncLockBitstream(s->encoder, &lck) != NV_ENC_SUCCESS) {
            s->api.nvEncUnmapInputResource(s->encoder, map_p.mappedResource);
            rc = -25;
            break;
        }
        int cb_rc = append_fn(cb_ctx, (const uint8_t *)lck.bitstreamBufferPtr, (size_t)lck.bitstreamSizeInBytes);
        s->api.nvEncUnlockBitstream(s->encoder, s->bs_buf);
        s->api.nvEncUnmapInputResource(s->encoder, map_p.mappedResource);
        if (cb_rc != 0) { rc = -26; break; }
    }

    g_cuda->cuCtxPopCurrent(&prev);
    return rc;
}

/* ==================== PERSISTENT NVDEC SESSION ==================== */
typedef struct AbiNvDec {
    CUcontext       cu_ctx;
    CUvideoctxlock  ctx_lock;
    CUvideodecoder  decoder;
    uint32_t        width;
    uint32_t        height;
    uint32_t        num_surfaces;
    /* Per-call transient decode target */
    uint64_t        dst_dev_u64;
    uint8_t        *dst_host_ptr;
    uint32_t        max_frames;
    uint32_t        decoded_frames;
    CUstream        stream;
    int             last_err;
} AbiNvDec;

static int CUDAAPI cb_seq(void *ud, CUVIDEOFORMAT *fmt) {
    AbiNvDec *s = (AbiNvDec *)ud;
    if (fmt->chroma_format != cudaVideoChromaFormat_444) { s->last_err = -31; return 0; }
    uint32_t req = (uint32_t)fmt->min_num_decode_surfaces + 4;
    if (req < 8) req = 8;
    if (s->decoder != NULL) {
        return (int)s->num_surfaces;
    }
    CUVIDDECODECREATEINFO ci;
    memset(&ci, 0, sizeof(ci));
    ci.CodecType = fmt->codec;
    ci.ChromaFormat = cudaVideoChromaFormat_444;
    ci.OutputFormat = cudaVideoSurfaceFormat_YUV444;
    ci.bitDepthMinus8 = fmt->bit_depth_luma_minus8;
    ci.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
    ci.ulNumOutputSurfaces = 2;
    ci.ulCreationFlags = cudaVideoCreate_PreferCUVID;
    ci.ulNumDecodeSurfaces = req;
    ci.vidLock = s->ctx_lock;
    ci.ulWidth = fmt->coded_width;
    ci.ulHeight = fmt->coded_height;
    ci.ulMaxWidth = fmt->coded_width;
    ci.ulMaxHeight = fmt->coded_height;
    ci.display_area.left = 0;
    ci.display_area.top = 0;
    ci.display_area.right = (short)s->width;
    ci.display_area.bottom = (short)s->height;
    ci.ulTargetWidth = s->width;
    ci.ulTargetHeight = s->height;
    ci.target_rect.left = 0;
    ci.target_rect.top = 0;
    ci.target_rect.right = (short)s->width;
    ci.target_rect.bottom = (short)s->height;
    if (g_cuvid->cuvidCreateDecoder(&s->decoder, &ci) != CUDA_SUCCESS) {
        s->last_err = -32;
        return 0;
    }
    s->num_surfaces = req;
    return (int)req;
}

static int CUDAAPI cb_decode(void *ud, CUVIDPICPARAMS *pic) {
    AbiNvDec *s = (AbiNvDec *)ud;
    if (!s->decoder) { s->last_err = -33; return 0; }
    if (g_cuvid->cuvidDecodePicture(s->decoder, pic) != CUDA_SUCCESS) {
        s->last_err = -34;
        return 0;
    }
    return 1;
}

static int CUDAAPI cb_display(void *ud, CUVIDPARSERDISPINFO *disp) {
    AbiNvDec *s = (AbiNvDec *)ud;
    if (!disp || !s->decoder) return 1;
    if (s->decoded_frames >= s->max_frames) return 1;

    CUVIDPROCPARAMS vpp;
    memset(&vpp, 0, sizeof(vpp));
    vpp.progressive_frame = disp->progressive_frame;
    vpp.top_field_first = disp->top_field_first;
    vpp.output_stream = s->stream;

    unsigned long long src_dev = 0;
    unsigned int src_pitch = 0;
    if (g_cuvid->cuvidMapVideoFrame(s->decoder, disp->picture_index, &src_dev, &src_pitch, &vpp) != CUDA_SUCCESS) {
        s->last_err = -35;
        return 0;
    }

    size_t frame_bytes = (size_t)3 * (size_t)s->width * (size_t)s->height;
    CUDA_MEMCPY2D cp;
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    cp.srcDevice = (CUdeviceptr)src_dev;
    cp.srcPitch = (size_t)src_pitch;
    cp.dstPitch = (size_t)s->width;
    cp.WidthInBytes = (size_t)s->width;
    cp.Height = (size_t)(3 * s->height);
    if (s->dst_host_ptr != NULL) {
        cp.dstMemoryType = CU_MEMORYTYPE_HOST;
        cp.dstHost = s->dst_host_ptr + (size_t)s->decoded_frames * frame_bytes;
        CUresult mr = g_cuda->cuMemcpy2D(&cp);
        g_cuvid->cuvidUnmapVideoFrame(s->decoder, src_dev);
        if (mr != CUDA_SUCCESS) {
            s->last_err = -36;
            return 0;
        }
    } else {
        cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.dstDevice = (CUdeviceptr)(s->dst_dev_u64 + (uint64_t)s->decoded_frames * (uint64_t)frame_bytes);
        CUresult mr = g_cuda->cuMemcpy2DAsync(&cp, s->stream);
        /* Ensure D2D copy completes before unmapping so NVDEC cannot overwrite the output surface on the next frame */
        CUresult sr = g_cuda->cuStreamSynchronize(s->stream);
        g_cuvid->cuvidUnmapVideoFrame(s->decoder, src_dev);
        if (mr != CUDA_SUCCESS || sr != CUDA_SUCCESS) {
            s->last_err = -36;
            return 0;
        }
    }
    s->decoded_frames++;
    return 1;
}

void abi_nvdec_close(AbiNvDec *s) {
    if (!s) return;
    CUcontext prev = NULL;
    int pushed = (s->cu_ctx && g_cuda && g_cuda->cuCtxPushCurrent(s->cu_ctx) == CUDA_SUCCESS);
    if (s->decoder) g_cuvid->cuvidDestroyDecoder(s->decoder);
    if (s->ctx_lock) g_cuvid->cuvidCtxLockDestroy(s->ctx_lock);
    if (pushed) g_cuda->cuCtxPopCurrent(&prev);
    free(s);
}

int abi_nvdec_open(void *cu_ctx_v, uint32_t width, uint32_t height, AbiNvDec **out_s) {
    if (!g_loaded && abi_load_libs() != 0) return -1;
    AbiNvDec *s = (AbiNvDec *)calloc(1, sizeof(AbiNvDec));
    if (!s) return -2;
    s->cu_ctx = (CUcontext)cu_ctx_v;
    s->width = width;
    s->height = height;
    s->num_surfaces = 8;
    if (g_cuvid->cuvidCtxLockCreate(&s->ctx_lock, s->cu_ctx) != CUDA_SUCCESS) {
        abi_nvdec_close(s);
        return -30;
    }
    *out_s = s;
    return 0;
}

int abi_nvdec_decode_to_gpu(
    AbiNvDec *s, const uint8_t *bs_ptr, size_t bs_len,
    uint64_t dst_dev_u64, uint32_t max_frames, uint64_t stream_u64, uint32_t *out_frames
) {
    CUcontext prev = NULL;
    if (g_cuda->cuCtxPushCurrent(s->cu_ctx) != CUDA_SUCCESS) return -39;

    s->dst_dev_u64 = dst_dev_u64;
    s->dst_host_ptr = NULL;
    s->max_frames = max_frames;
    s->decoded_frames = 0;
    s->stream = (CUstream)(uintptr_t)stream_u64;
    s->last_err = 0;

    CUVIDPARSERPARAMS pp;
    memset(&pp, 0, sizeof(pp));
    pp.CodecType = cudaVideoCodec_HEVC;
    pp.ulMaxNumDecodeSurfaces = s->num_surfaces;
    pp.ulMaxDisplayDelay = 0;
    pp.pUserData = s;
    pp.pfnSequenceCallback = cb_seq;
    pp.pfnDecodePicture = cb_decode;
    pp.pfnDisplayPicture = cb_display;

    CUvideoparser parser = NULL;
    if (g_cuvid->cuvidCreateVideoParser(&parser, &pp) != CUDA_SUCCESS) {
        g_cuda->cuCtxPopCurrent(&prev);
        return -37;
    }

    CUVIDSOURCEDATAPACKET pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.payload = bs_ptr;
    pkt.payload_size = (tcu_ulong)bs_len;
    pkt.flags = 0;
    CUresult r1 = g_cuvid->cuvidParseVideoData(parser, &pkt);

    memset(&pkt, 0, sizeof(pkt));
    pkt.flags = CUVID_PKT_ENDOFSTREAM;
    CUresult r2 = g_cuvid->cuvidParseVideoData(parser, &pkt);

    g_cuvid->cuvidDestroyVideoParser(parser);
    g_cuda->cuCtxPopCurrent(&prev);

    if (s->last_err != 0) return s->last_err;
    if (r1 != CUDA_SUCCESS || r2 != CUDA_SUCCESS) return -38;
    *out_frames = s->decoded_frames;
    return 0;
}

int abi_nvdec_decode_to_host(
    AbiNvDec *s, const uint8_t *bs_ptr, size_t bs_len,
    uint8_t *dst_host, uint32_t max_frames, uint32_t *out_frames
) {
    CUcontext prev = NULL;
    if (g_cuda->cuCtxPushCurrent(s->cu_ctx) != CUDA_SUCCESS) return -39;

    s->dst_dev_u64 = 0;
    s->dst_host_ptr = dst_host;
    s->max_frames = max_frames;
    s->decoded_frames = 0;
    s->stream = NULL;
    s->last_err = 0;

    CUVIDPARSERPARAMS pp;
    memset(&pp, 0, sizeof(pp));
    pp.CodecType = cudaVideoCodec_HEVC;
    pp.ulMaxNumDecodeSurfaces = s->num_surfaces;
    pp.ulMaxDisplayDelay = 0;
    pp.pUserData = s;
    pp.pfnSequenceCallback = cb_seq;
    pp.pfnDecodePicture = cb_decode;
    pp.pfnDisplayPicture = cb_display;

    CUvideoparser parser = NULL;
    if (g_cuvid->cuvidCreateVideoParser(&parser, &pp) != CUDA_SUCCESS) {
        g_cuda->cuCtxPopCurrent(&prev);
        return -37;
    }

    CUVIDSOURCEDATAPACKET pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.payload = bs_ptr;
    pkt.payload_size = (tcu_ulong)bs_len;
    pkt.flags = 0;
    CUresult r1 = g_cuvid->cuvidParseVideoData(parser, &pkt);

    memset(&pkt, 0, sizeof(pkt));
    pkt.flags = CUVID_PKT_ENDOFSTREAM;
    CUresult r2 = g_cuvid->cuvidParseVideoData(parser, &pkt);

    g_cuvid->cuvidDestroyVideoParser(parser);
    g_cuda->cuCtxPopCurrent(&prev);

    if (s->last_err != 0) return s->last_err;
    if (r1 != CUDA_SUCCESS || r2 != CUDA_SUCCESS) return -38;
    *out_frames = s->decoded_frames;
    return 0;
}
