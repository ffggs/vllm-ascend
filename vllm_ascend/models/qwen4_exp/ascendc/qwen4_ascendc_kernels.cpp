// SPDX-License-Identifier: Apache-2.0
// Fused BF16 SwiGLU + Per-Row Dynamic INT8 Quantization kernels (Ascend A3 / dav-2201).
// Supports:
//   - N_HALF = 640 (Qwen3.8-Flash-Next W4A8 MoE intermediate size)
//   - N_HALF = 512 (Qwen4-35B-A3B W4A8 MoE intermediate size)
//   - Standard variant (M rows) and Zero-D2H OOD-safe group_list-trimmed variant
//     (reads active row count = sum(group_list) on device, skipping trailing slack rows).

#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

template <int32_t N_HALF_T, int32_t B_ROWS_T>
class FusedSwiGLUDynamicQuantBf16Kernel {
public:
    static constexpr int32_t N_HALF = N_HALF_T;
    static constexpr int32_t N_FULL = N_HALF_T * 2;
    static constexpr int32_t B_ROWS = B_ROWS_T;
    static constexpr int32_t BUF_NUM = 2;

    __aicore__ inline FusedSwiGLUDynamicQuantBf16Kernel() {}

    __aicore__ inline void Init(
        GM_ADDR h1_gm, GM_ADDR out_q_gm, GM_ADDR out_s_gm, int32_t M, int32_t core_num,
        GM_ADDR gl_gm = nullptr, int32_t num_experts = 0)
    {
        h1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h1_gm));
        outQGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_q_gm));
        outSGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_s_gm));

        pipe_.InitBuffer(inGateQue_, BUF_NUM, B_ROWS * N_HALF * sizeof(bfloat16_t));
        pipe_.InitBuffer(inUpQue_, BUF_NUM, B_ROWS * N_HALF * sizeof(bfloat16_t));
        pipe_.InitBuffer(outQQue_, BUF_NUM, B_ROWS * N_HALF * sizeof(int8_t));
        pipe_.InitBuffer(outSQue_, BUF_NUM, 32 * sizeof(float));

        pipe_.InitBuffer(gateF32Buf_, B_ROWS * N_HALF * sizeof(float));
        pipe_.InitBuffer(upF32Buf_, B_ROWS * N_HALF * sizeof(float));
        pipe_.InitBuffer(tmpF32Buf_, B_ROWS * N_HALF * sizeof(float));
        pipe_.InitBuffer(halfBuf_, B_ROWS * N_HALF * sizeof(half));
        pipe_.InitBuffer(maxWorkBuf_, 128 * sizeof(float));
        pipe_.InitBuffer(maxOutBuf_, 16 * sizeof(float));

        int32_t M_eff = M;
        if (num_experts > 0 && gl_gm != nullptr) {
            pipe_.InitBuffer(glBuf_, 512 * sizeof(int64_t));
            GlobalTensor<int64_t> glGm;
            glGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(gl_gm));
            LocalTensor<int64_t> glUb = glBuf_.Get<int64_t>();
            DataCopyExtParams extGl{1, static_cast<uint32_t>(num_experts * sizeof(int64_t)), 0, 0, 0};
            DataCopyPadExtParams<int64_t> padGl{false, 0, 0, 0};
            DataCopyPad(glUb, glGm[0], extGl, padGl);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
            int64_t sum_m = 0;
            for (int32_t e = 0; e < num_experts; ++e) {
                sum_m += glUb.GetValue(e);
            }
            if (sum_m < 0) sum_m = 0;
            if (sum_m < static_cast<int64_t>(M_eff)) {
                M_eff = static_cast<int32_t>(sum_m);
            }
        }

        int32_t cid = GetBlockIdx();
        int32_t base_r = M_eff / core_num;
        int32_t rem = M_eff % core_num;
        if (cid < rem) {
            r_start_ = cid * (base_r + 1);
            r_count_ = base_r + 1;
        } else {
            r_start_ = rem * (base_r + 1) + (cid - rem) * base_r;
            r_count_ = base_r;
        }
    }

    __aicore__ inline void CopyIn(int32_t r_abs, int32_t cur_b)
    {
        DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(cur_b);
        cp.blockLen = static_cast<uint16_t>((N_HALF * sizeof(bfloat16_t)) / 32);
        cp.srcStride = static_cast<uint16_t>((N_HALF * sizeof(bfloat16_t)) / 32);
        cp.dstStride = 0;

        int64_t base = static_cast<int64_t>(r_abs) * N_FULL;
        LocalTensor<bfloat16_t> gIn = inGateQue_.AllocTensor<bfloat16_t>();
        DataCopy(gIn, h1Gm_[base], cp);
        inGateQue_.EnQue(gIn);

        LocalTensor<bfloat16_t> uIn = inUpQue_.AllocTensor<bfloat16_t>();
        DataCopy(uIn, h1Gm_[base + N_HALF], cp);
        inUpQue_.EnQue(uIn);
    }

    __aicore__ inline void Compute(int32_t cur_b)
    {
        int32_t elems = cur_b * N_HALF;
        LocalTensor<bfloat16_t> gIn = inGateQue_.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> uIn = inUpQue_.DeQue<bfloat16_t>();
        LocalTensor<int8_t> qOut = outQQue_.AllocTensor<int8_t>();
        LocalTensor<float> sOut = outSQue_.AllocTensor<float>();
        SetFlag<HardEvent::V_S>(EVENT_ID1);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);

        LocalTensor<float> gF32 = gateF32Buf_.Get<float>();
        LocalTensor<float> uF32 = upF32Buf_.Get<float>();
        LocalTensor<float> tmpF32 = tmpF32Buf_.Get<float>();
        LocalTensor<half> hBuf = halfBuf_.Get<half>();
        LocalTensor<float> maxWork = maxWorkBuf_.Get<float>();
        LocalTensor<float> maxOut = maxOutBuf_.Get<float>();

        Cast(gF32, gIn, RoundMode::CAST_NONE, elems);
        Cast(uF32, uIn, RoundMode::CAST_NONE, elems);
        inGateQue_.FreeTensor(gIn);
        inUpQue_.FreeTensor(uIn);
        PipeBarrier<PIPE_V>();

        // SwiGLU: silu(g) * u = (g / (1 + exp(-g))) * u
        Muls(tmpF32, gF32, -1.0f, elems);
        PipeBarrier<PIPE_V>();
        Exp(tmpF32, tmpF32, elems);
        PipeBarrier<PIPE_V>();
        Adds(tmpF32, tmpF32, 1.0f, elems);
        PipeBarrier<PIPE_V>();
        Div(gF32, gF32, tmpF32, elems);
        PipeBarrier<PIPE_V>();
        Mul(gF32, gF32, uF32, elems);
        PipeBarrier<PIPE_V>();

        // Per-row absmax dynamic INT8 quantization
        Abs(tmpF32, gF32, elems);
        PipeBarrier<PIPE_V>();

        for (int32_t i = 0; i < cur_b; ++i) {
            if constexpr (N_HALF == 640) {
                BlockReduceMax<float>(maxWork, tmpF32[i * N_HALF], 10, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Max(maxWork[0], maxWork[0], maxWork[64], 16);
                PipeBarrier<PIPE_V>();
                WholeReduceMax<float>(maxOut, maxWork, 64, 1, 1, 1, 8);
            } else if constexpr (N_HALF == 512) {
                BlockReduceMax<float>(maxWork, tmpF32[i * N_HALF], 8, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceMax<float>(maxOut, maxWork, 64, 1, 1, 1, 8);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            float amax = maxOut.GetValue(0);
            float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            sOut.SetValue(i, sc);
            Muls(gF32[i * N_HALF], gF32[i * N_HALF], inv_sc, N_HALF);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        PipeBarrier<PIPE_V>();

        Cast(hBuf, gF32, RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();
        Cast(qOut, hBuf, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_V>();

        outQQue_.EnQue(qOut);
        outSQue_.EnQue(sOut);
    }

    __aicore__ inline void CopyOut(int32_t r_abs, int32_t cur_b)
    {
        LocalTensor<int8_t> qOut = outQQue_.DeQue<int8_t>();
        DataCopy(outQGm_[static_cast<int64_t>(r_abs) * N_HALF], qOut, cur_b * N_HALF);
        outQQue_.FreeTensor(qOut);

        LocalTensor<float> sOut = outSQue_.DeQue<float>();
        DataCopyExtParams extParams{1, static_cast<uint32_t>(cur_b * sizeof(float)), 0, 0, 0};
        DataCopyPad(outSGm_[static_cast<int64_t>(r_abs)], sOut, extParams);
        outSQue_.FreeTensor(sOut);
    }

    __aicore__ inline void Process()
    {
        if (r_count_ <= 0) return;
        for (int32_t off = 0; off < r_count_; off += B_ROWS) {
            int32_t cur_b = (r_count_ - off < B_ROWS) ? (r_count_ - off) : B_ROWS;
            CopyIn(r_start_ + off, cur_b);
            Compute(cur_b);
            CopyOut(r_start_ + off, cur_b);
        }
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUF_NUM> inGateQue_, inUpQue_;
    TQue<QuePosition::VECOUT, BUF_NUM> outQQue_, outSQue_;
    TBuf<QuePosition::VECCALC> gateF32Buf_, upF32Buf_, tmpF32Buf_, halfBuf_, maxWorkBuf_, maxOutBuf_, glBuf_;
    GlobalTensor<bfloat16_t> h1Gm_;
    GlobalTensor<int8_t> outQGm_;
    GlobalTensor<float> outSGm_;
    int32_t r_start_{0}, r_count_{0};
};

extern "C" __global__ __aicore__ void fused_swiglu_dynamic_quant_bf16_kernel(
    GM_ADDR h1_gm, GM_ADDR out_q_gm, GM_ADDR out_s_gm, int32_t M, int32_t core_num)
{
    FusedSwiGLUDynamicQuantBf16Kernel<640, 6> op;
    op.Init(h1_gm, out_q_gm, out_s_gm, M, core_num, nullptr, 0);
    op.Process();
}

extern "C" __global__ __aicore__ void fused_swiglu_dynamic_quant_gl_bf16_kernel(
    GM_ADDR h1_gm, GM_ADDR out_q_gm, GM_ADDR out_s_gm, GM_ADDR gl_gm, int32_t M, int32_t num_experts, int32_t core_num)
{
    FusedSwiGLUDynamicQuantBf16Kernel<640, 6> op;
    op.Init(h1_gm, out_q_gm, out_s_gm, M, core_num, gl_gm, num_experts);
    op.Process();
}

extern "C" __global__ __aicore__ void fused_swiglu_dynamic_quant_bf16_512_kernel(
    GM_ADDR h1_gm, GM_ADDR out_q_gm, GM_ADDR out_s_gm, int32_t M, int32_t core_num)
{
    FusedSwiGLUDynamicQuantBf16Kernel<512, 8> op;
    op.Init(h1_gm, out_q_gm, out_s_gm, M, core_num, nullptr, 0);
    op.Process();
}

extern "C" __global__ __aicore__ void fused_swiglu_dynamic_quant_gl_bf16_512_kernel(
    GM_ADDR h1_gm, GM_ADDR out_q_gm, GM_ADDR out_s_gm, GM_ADDR gl_gm, int32_t M, int32_t num_experts, int32_t core_num)
{
    FusedSwiGLUDynamicQuantBf16Kernel<512, 8> op;
    op.Init(h1_gm, out_q_gm, out_s_gm, M, core_num, gl_gm, num_experts);
    op.Process();
}

extern "C" void launch_fused_swiglu_dynamic_quant_bf16(
    void* stream, int32_t block_dim, void* h1_gm, void* out_q_gm, void* out_s_gm, int32_t M)
{
    fused_swiglu_dynamic_quant_bf16_kernel<<<block_dim, nullptr, stream>>>(
        static_cast<uint8_t*>(h1_gm), static_cast<uint8_t*>(out_q_gm), static_cast<uint8_t*>(out_s_gm),
        M, block_dim);
}

extern "C" void launch_fused_swiglu_dynamic_quant_gl_bf16(
    void* stream, int32_t block_dim, void* h1_gm, void* out_q_gm, void* out_s_gm,
    void* gl_gm, int32_t M, int32_t num_experts)
{
    fused_swiglu_dynamic_quant_gl_bf16_kernel<<<block_dim, nullptr, stream>>>(
        static_cast<uint8_t*>(h1_gm), static_cast<uint8_t*>(out_q_gm), static_cast<uint8_t*>(out_s_gm),
        static_cast<uint8_t*>(gl_gm), M, num_experts, block_dim);
}

extern "C" void launch_fused_swiglu_dynamic_quant_bf16_512(
    void* stream, int32_t block_dim, void* h1_gm, void* out_q_gm, void* out_s_gm, int32_t M)
{
    fused_swiglu_dynamic_quant_bf16_512_kernel<<<block_dim, nullptr, stream>>>(
        static_cast<uint8_t*>(h1_gm), static_cast<uint8_t*>(out_q_gm), static_cast<uint8_t*>(out_s_gm),
        M, block_dim);
}

extern "C" void launch_fused_swiglu_dynamic_quant_gl_bf16_512(
    void* stream, int32_t block_dim, void* h1_gm, void* out_q_gm, void* out_s_gm,
    void* gl_gm, int32_t M, int32_t num_experts)
{
    fused_swiglu_dynamic_quant_gl_bf16_512_kernel<<<block_dim, nullptr, stream>>>(
        static_cast<uint8_t*>(h1_gm), static_cast<uint8_t*>(out_q_gm), static_cast<uint8_t*>(out_s_gm),
        static_cast<uint8_t*>(gl_gm), M, num_experts, block_dim);
}
