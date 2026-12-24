// SPDX-License-Identifier: Apache-2.0
#include "swiglu_bf16_dynamic_quant_tiling_data.h"
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {
constexpr uint32_t kElemPerRepFp32 = 64u;
constexpr uint32_t kMaxRepeat = 255u;
constexpr float kInt8Max = 127.0f;
constexpr float kInvInt8Max = 1.0f / 127.0f;
constexpr int32_t kScaleChunk = 64;

__aicore__ inline void ReduceMaxInplaceFp32(const LocalTensor<float>& src, uint32_t count) {
    uint64_t reps = count >> 6;
    uint64_t offsets = reps << 6;
    uint64_t rems = count & 0x3fu;
    if (reps > 1) {
        if (reps - 1 > kMaxRepeat) {
            Max(src, src[kElemPerRepFp32], src, kElemPerRepFp32, kMaxRepeat, {1, 1, 1, 0, 8, 0});
            PipeBarrier<PIPE_V>();
            Max(src, src[kElemPerRepFp32 * (kMaxRepeat + 1)], src, kElemPerRepFp32,
                static_cast<uint8_t>(reps - kMaxRepeat - 1), {1, 1, 1, 0, 8, 0});
        } else {
            Max(src, src[kElemPerRepFp32], src, kElemPerRepFp32, static_cast<uint8_t>(reps - 1), {1, 1, 1, 0, 8, 0});
        }
        PipeBarrier<PIPE_V>();
    }
    if (rems > 0 && offsets > 0) {
        Max(src, src[offsets], src, static_cast<uint64_t>(rems), 1, {1, 1, 1, 0, 8, 0});
        PipeBarrier<PIPE_V>();
    }
    uint32_t mask = (reps > 0) ? kElemPerRepFp32 : count;
    WholeReduceMax(src, src, mask, 1, 8, 1, 8);
}

__aicore__ inline void MulBroadcast8(const LocalTensor<float>& dst, const LocalTensor<float>& src,
                                     const LocalTensor<float>& brcb8, uint32_t count) {
    uint32_t reps = count >> 6;
    uint32_t off = 0;
    while (reps > 0) {
        uint32_t cur = (reps > kMaxRepeat) ? kMaxRepeat : reps;
        Mul(dst[off], src[off], brcb8, kElemPerRepFp32, static_cast<uint8_t>(cur), {1, 1, 0, 8, 8, 0});
        off += cur * kElemPerRepFp32;
        reps -= cur;
    }
}

class SwigluBf16DynamicQuantKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR scale,
                                const SwigluBf16DynamicQuantTilingData* __restrict tiling, TPipe* pipe) {
        pPipe = pipe;
        halfCols = static_cast<uint32_t>(tiling->halfCols);
        totalCols = halfCols * 2u;
        uint32_t blockIdx = GetBlockIdx();
        int64_t startRow = 0;
        if (blockIdx < static_cast<uint32_t>(tiling->headCoreNum)) {
            rowCount = tiling->rowPerHeadCore;
            startRow = static_cast<int64_t>(blockIdx) * tiling->rowPerHeadCore;
        } else {
            rowCount = tiling->rowPerTailCore;
            startRow = static_cast<int64_t>(tiling->headCoreNum) * tiling->rowPerHeadCore +
                       static_cast<int64_t>(blockIdx - static_cast<uint32_t>(tiling->headCoreNum)) *
                           tiling->rowPerTailCore;
        }

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x) + startRow * totalCols,
                            static_cast<uint64_t>(rowCount) * totalCols);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y) + startRow * halfCols,
                            static_cast<uint64_t>(rowCount) * halfCols);
        scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale) + startRow,
                                static_cast<uint64_t>(rowCount));

        // Double-buffer input when UB fits comfortably (halfCols <= 8704 -> 150KB < 192KB)
        inBufNum = (halfCols <= 8704u) ? 2 : 1;
        pPipe->InitBuffer(inQueue, inBufNum, totalCols * sizeof(bfloat16_t));
        pPipe->InitBuffer(outQueue, 2, halfCols * sizeof(int8_t));
        pPipe->InitBuffer(x1Buf, halfCols * sizeof(float));
        pPipe->InitBuffer(tmpBuf, halfCols * sizeof(float));
        pPipe->InitBuffer(constBuf, 128u * sizeof(float));
        pPipe->InitBuffer(scaleQueue, 2, kScaleChunk * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (rowCount <= 0) {
            return;
        }
        LocalTensor<float> cAll = constBuf.Get<float>();
        LocalTensor<float> constScale = cAll[0];
        LocalTensor<float> constInvScale = cAll[8];
        LocalTensor<float> quantScaleTmp = cAll[16];
        LocalTensor<float> brcbTmp = cAll[64];  // Brcb writes 64 floats (256B)
        Duplicate<float>(constScale, kInt8Max, 8);
        Duplicate<float>(constInvScale, kInvInt8Max, 8);
        PipeBarrier<PIPE_V>();

        LocalTensor<float> x1Fp32 = x1Buf.Get<float>();
        LocalTensor<float> tmpFp32 = tmpBuf.Get<float>();
        LocalTensor<bfloat16_t> bf16Tmp = tmpFp32.ReinterpretCast<bfloat16_t>();
        LocalTensor<int16_t> tmpInt16 = tmpFp32.ReinterpretCast<int16_t>();
        LocalTensor<half> tmpHalf = tmpFp32.ReinterpretCast<half>()[halfCols];

        int32_t scaleBase = 0;
        LocalTensor<float> scaleLocal = scaleQueue.AllocTensor<float>();

        for (int32_t r = 0; r < rowCount; ++r) {
            // 1. CopyIn [x1, x2]
            LocalTensor<bfloat16_t> inLocal = inQueue.AllocTensor<bfloat16_t>();
            DataCopy(inLocal, xGm[static_cast<uint64_t>(r) * totalCols], totalCols);
            inQueue.EnQue(inLocal);

            inLocal = inQueue.DeQue<bfloat16_t>();
            // 2. Compute exact FP32 SwiGLU: silu(x1) * x2
            Cast(x1Fp32, inLocal[0], RoundMode::CAST_NONE, halfCols);
            PipeBarrier<PIPE_V>();
            Muls(tmpFp32, x1Fp32, -1.0f, halfCols);
            PipeBarrier<PIPE_V>();
            Exp(tmpFp32, tmpFp32, halfCols);
            PipeBarrier<PIPE_V>();
            Adds(tmpFp32, tmpFp32, 1.0f, halfCols);
            PipeBarrier<PIPE_V>();
            Div(x1Fp32, x1Fp32, tmpFp32, halfCols);
            PipeBarrier<PIPE_V>();
            Cast(tmpFp32, inLocal[halfCols], RoundMode::CAST_NONE, halfCols);
            PipeBarrier<PIPE_V>();
            inQueue.FreeTensor(inLocal);

            Mul(x1Fp32, x1Fp32, tmpFp32, halfCols);
            PipeBarrier<PIPE_V>();

            // 3. Exact BF16 round-trip (matches torch_npu.npu_swiglu to 0 ULP)
            Cast(bf16Tmp, x1Fp32, RoundMode::CAST_RINT, halfCols);
            PipeBarrier<PIPE_V>();
            Cast(x1Fp32, bf16Tmp, RoundMode::CAST_NONE, halfCols);
            PipeBarrier<PIPE_V>();

            // 4. Exact CANN DynamicQuant (verbatim from dynamic_quant_db.h)
            Abs(tmpFp32, x1Fp32, halfCols);
            PipeBarrier<PIPE_V>();
            ReduceMaxInplaceFp32(tmpFp32, halfCols);
            PipeBarrier<PIPE_V>();
            Brcb(brcbTmp, tmpFp32, 1, {1, 8});
            PipeBarrier<PIPE_V>();
            Div(quantScaleTmp, constScale, brcbTmp, 8);
            PipeBarrier<PIPE_V>();
            MulBroadcast8(x1Fp32, x1Fp32, quantScaleTmp, halfCols);
            PipeBarrier<PIPE_V>();

            const int32_t sIdx = r - scaleBase;
            uint64_t mask[2] = {1ULL << (sIdx & 7), 0ULL};
            Mul(scaleLocal[sIdx & ~7], brcbTmp, constInvScale, mask, 1, {1, 1, 0, 8, 8, 0});

            Cast(tmpInt16, x1Fp32, RoundMode::CAST_RINT, halfCols);
            PipeBarrier<PIPE_V>();
            Cast(tmpHalf, tmpInt16, RoundMode::CAST_ROUND, halfCols);
            PipeBarrier<PIPE_V>();

            LocalTensor<int8_t> outLocal = outQueue.AllocTensor<int8_t>();
            Cast(outLocal, tmpHalf, RoundMode::CAST_TRUNC, halfCols);
            PipeBarrier<PIPE_V>();
            outQueue.EnQue(outLocal);

            outLocal = outQueue.DeQue<int8_t>();
            DataCopy(yGm[static_cast<uint64_t>(r) * halfCols], outLocal, halfCols);
            outQueue.FreeTensor(outLocal);

            if (sIdx + 1 == kScaleChunk || r + 1 == rowCount) {
                const uint32_t sCount = static_cast<uint32_t>(sIdx + 1);
                scaleQueue.EnQue(scaleLocal);
                scaleLocal = scaleQueue.DeQue<float>();
                DataCopyExtParams sParams{1, static_cast<uint32_t>(sCount * sizeof(float)), 0, 0, 0};
                DataCopyPad(scaleGm[scaleBase], scaleLocal, sParams);
                scaleQueue.FreeTensor(scaleLocal);
                scaleBase = r + 1;
                if (r + 1 < rowCount) {
                    scaleLocal = scaleQueue.AllocTensor<float>();
                }
            }
        }
    }

private:
    TPipe* pPipe = nullptr;
    uint32_t halfCols = 0;
    uint32_t totalCols = 0;
    int32_t rowCount = 0;
    int32_t inBufNum = 1;

    GlobalTensor<bfloat16_t> xGm;
    GlobalTensor<int8_t> yGm;
    GlobalTensor<float> scaleGm;

    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    TQue<QuePosition::VECOUT, 2> scaleQueue;
    TBuf<TPosition::VECCALC> x1Buf;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> constBuf;
};
}  // namespace

extern "C" __global__ __aicore__ void swiglu_bf16_dynamic_quant(
    GM_ADDR x, GM_ADDR y, GM_ADDR scale, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SwigluBf16DynamicQuantTilingData);
    GET_TILING_DATA(tilingData, tiling);
    if (GetBlockIdx() >= static_cast<uint32_t>(tilingData.coreNum)) {
        return;
    }
    TPipe pipe;
    SwigluBf16DynamicQuantKernel op;
    op.Init(x, y, scale, &tilingData, &pipe);
    op.Process();
}
