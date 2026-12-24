// SPDX-License-Identifier: Apache-2.0
#include "gated_rmsnorm_bf16_dynamic_quant_tiling_data.h"
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {
constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kElemPerRepFp32 = 64u;
constexpr float kInt8Max = 127.0f;
constexpr float kInvInt8Max = 1.0f / 127.0f;
constexpr int32_t kScaleChunk = 64;

__aicore__ inline void ReduceMaxInplaceFp32(const LocalTensor<float>& src, uint32_t count) {
    uint64_t reps = count >> 6;
    uint64_t offsets = reps << 6;
    uint64_t rems = count & 0x3fu;
    if (reps > 1) {
        Max(src, src[kElemPerRepFp32], src, kElemPerRepFp32, static_cast<uint8_t>(reps - 1), {1, 1, 1, 0, 8, 0});
        PipeBarrier<PIPE_V>();
    }
    if (rems > 0 && offsets > 0) {
        Max(src, src[offsets], src, static_cast<uint64_t>(rems), 1, {1, 1, 1, 0, 8, 0});
        PipeBarrier<PIPE_V>();
    }
    uint32_t mask = (reps > 0) ? kElemPerRepFp32 : count;
    WholeReduceMax(src, src, mask, 1, 8, 1, 8);
}

template <bool kWeightFp32>
class GatedRmsNormBf16DynamicQuantKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, GM_ADDR weight, GM_ADDR y, GM_ADDR scale,
                                const GatedRmsnormBf16DynamicQuantTilingData* __restrict tiling, TPipe* pipe) {
        pPipe = pipe;
        numHeads = static_cast<uint32_t>(tiling->numHeads);
        width = numHeads * kHeadDim;
        eps = tiling->eps;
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

        const uint64_t totalElems = static_cast<uint64_t>(rowCount) * width;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x) + startRow * width, totalElems);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(z) + startRow * width, totalElems);
        if constexpr (kWeightFp32) {
            wGmF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weight), kHeadDim);
        } else {
            wGmB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight), kHeadDim);
        }
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y) + startRow * width, totalElems);
        scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale) + startRow,
                                static_cast<uint64_t>(rowCount));

        pPipe->InitBuffer(inQueueX, 2, width * sizeof(bfloat16_t));
        pPipe->InitBuffer(inQueueZ, 2, width * sizeof(bfloat16_t));
        pPipe->InitBuffer(outQueue, 2, width * sizeof(int8_t));
        pPipe->InitBuffer(scaleQueue, 2, kScaleChunk * sizeof(float));
        pPipe->InitBuffer(xFp32Buf, width * sizeof(float));
        pPipe->InitBuffer(zFp32Buf, width * sizeof(float));
        pPipe->InitBuffer(tmpFp32Buf, width * sizeof(float));
        pPipe->InitBuffer(wTiledBuf, width * sizeof(float));
        pPipe->InitBuffer(oneBuf, width * sizeof(float));
        // scratchBuf: rstdVec[64] + rstdBrcb[512] + constScale[8] + constInvScale[8] + quantScaleTmp[8] + pad[40] + brcbTmp[64] = 704 floats
        pPipe->InitBuffer(scratchBuf, 768u * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (rowCount <= 0) {
            return;
        }
        LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
        LocalTensor<float> zFp32 = zFp32Buf.Get<float>();
        LocalTensor<float> tmpFp32 = tmpFp32Buf.Get<float>();
        LocalTensor<float> wTiled = wTiledBuf.Get<float>();
        LocalTensor<float> oneWidth = oneBuf.Get<float>();
        LocalTensor<float> scratch = scratchBuf.Get<float>();

        LocalTensor<float> rstdVec = scratch[0];           // up to 64 heads
        LocalTensor<float> rstdBrcb = scratch[64];         // up to 64 * 8 = 512 floats
        LocalTensor<float> constScale = scratch[576];      // 8
        LocalTensor<float> constInvScale = scratch[584];   // 8
        LocalTensor<float> quantScaleTmp = scratch[592];   // 8
        LocalTensor<float> brcbTmp = scratch[640];         // 64 floats (256B) for Brcb

        // Load weight[128] once into wTiled[0..127] and replicate across all heads
        if constexpr (kWeightFp32) {
            DataCopy(wTiled, wGmF, kHeadDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        } else {
            LocalTensor<bfloat16_t> wTmp = tmpFp32.ReinterpretCast<bfloat16_t>();
            DataCopy(wTmp, wGmB, kHeadDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Cast(wTiled, wTmp, RoundMode::CAST_NONE, kHeadDim);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t h = 1; h < numHeads; ++h) {
            Adds(wTiled[h * kHeadDim], wTiled, 0.0f, kHeadDim);
        }
        Duplicate<float>(oneWidth, 1.0f, width);
        Duplicate<float>(constScale, kInt8Max, 8);
        Duplicate<float>(constInvScale, kInvInt8Max, 8);
        PipeBarrier<PIPE_V>();

        LocalTensor<bfloat16_t> bf16Tmp = tmpFp32.ReinterpretCast<bfloat16_t>();
        LocalTensor<int16_t> tmpInt16 = tmpFp32.ReinterpretCast<int16_t>();
        LocalTensor<half> tmpHalf = tmpFp32.ReinterpretCast<half>()[width];

        const uint8_t brcbReps = static_cast<uint8_t>((numHeads + 7u) / 8u);
        const uint8_t widthReps = static_cast<uint8_t>(width >> 6);
        int32_t scaleBase = 0;
        LocalTensor<float> scaleLocal = scaleQueue.AllocTensor<float>();

        for (int32_t r = 0; r < rowCount; ++r) {
            const uint64_t rowOff = static_cast<uint64_t>(r) * width;
            LocalTensor<bfloat16_t> xIn = inQueueX.AllocTensor<bfloat16_t>();
            LocalTensor<bfloat16_t> zIn = inQueueZ.AllocTensor<bfloat16_t>();
            DataCopy(xIn, xGm[rowOff], width);
            DataCopy(zIn, zGm[rowOff], width);
            inQueueX.EnQue(xIn);
            inQueueZ.EnQue(zIn);

            xIn = inQueueX.DeQue<bfloat16_t>();
            zIn = inQueueZ.DeQue<bfloat16_t>();
            Cast(xFp32, xIn, RoundMode::CAST_NONE, width);
            Cast(zFp32, zIn, RoundMode::CAST_NONE, width);
            PipeBarrier<PIPE_V>();
            inQueueX.FreeTensor(xIn);
            inQueueZ.FreeTensor(zIn);

            // 1. Vectorized per-head RMSNorm across all numHeads heads simultaneously (no head loop!)
            Mul(tmpFp32, xFp32, xFp32, width);
            PipeBarrier<PIPE_V>();
            // Fold each head's [0..63] + [64..127] in one vector instruction
            Add(tmpFp32, tmpFp32, tmpFp32[64], 64, static_cast<uint8_t>(numHeads), {1, 1, 1, 16, 16, 16});
            PipeBarrier<PIPE_V>();
            // Sum each head's 64 floats into rstdVec[0..numHeads-1] in one instruction
            WholeReduceSum(rstdVec, tmpFp32, 64, static_cast<uint8_t>(numHeads), 1, 1, 16);
            PipeBarrier<PIPE_V>();
            Muls(rstdVec, rstdVec, 1.0f / static_cast<float>(kHeadDim), numHeads);
            PipeBarrier<PIPE_V>();
            Adds(rstdVec, rstdVec, eps, numHeads);
            PipeBarrier<PIPE_V>();
            Sqrt(rstdVec, rstdVec, numHeads);
            PipeBarrier<PIPE_V>();
            Div(rstdVec, oneWidth, rstdVec, numHeads);
            PipeBarrier<PIPE_V>();
            // Broadcast rstdVec[h] -> 8 floats at rstdBrcb[h*8..h*8+7]
            Brcb(rstdBrcb, rstdVec, brcbReps, {1, 8});
            PipeBarrier<PIPE_V>();
            // Scale xFp32 by per-head rstd (first 64 + second 64 of each head)
            Mul(xFp32, xFp32, rstdBrcb, 64, static_cast<uint8_t>(numHeads), {1, 1, 0, 16, 16, 1});
            Mul(xFp32[64], xFp32[64], rstdBrcb, 64, static_cast<uint8_t>(numHeads), {1, 1, 0, 16, 16, 1});
            PipeBarrier<PIPE_V>();
            Mul(xFp32, xFp32, wTiled, width);

            // 2. Full-width SiLU(z) = z / (1 + exp(-z)) matching Triton-Ascend VDIV.f32
            Muls(tmpFp32, zFp32, -1.0f, width);
            PipeBarrier<PIPE_V>();
            Exp(tmpFp32, tmpFp32, width);
            PipeBarrier<PIPE_V>();
            Adds(tmpFp32, tmpFp32, 1.0f, width);
            PipeBarrier<PIPE_V>();
            Div(zFp32, zFp32, tmpFp32, width);
            PipeBarrier<PIPE_V>();
            Mul(xFp32, xFp32, zFp32, width);
            PipeBarrier<PIPE_V>();

            // 3. Exact BF16 round-trip before DynamicQuant (0-ULP parity with 2-op path)
            Cast(bf16Tmp, xFp32, RoundMode::CAST_RINT, width);
            PipeBarrier<PIPE_V>();
            Cast(xFp32, bf16Tmp, RoundMode::CAST_NONE, width);
            PipeBarrier<PIPE_V>();

            // 4. Exact CANN DynamicQuant (verbatim from dynamic_quant_db.h)
            Abs(tmpFp32, xFp32, width);
            PipeBarrier<PIPE_V>();
            ReduceMaxInplaceFp32(tmpFp32, width);
            PipeBarrier<PIPE_V>();
            Brcb(brcbTmp, tmpFp32, 1, {1, 8});
            PipeBarrier<PIPE_V>();
            Div(quantScaleTmp, constScale, brcbTmp, 8);
            PipeBarrier<PIPE_V>();
            Mul(xFp32, xFp32, quantScaleTmp, kElemPerRepFp32, widthReps, {1, 1, 0, 8, 8, 0});
            PipeBarrier<PIPE_V>();

            const int32_t sIdx = r - scaleBase;
            uint64_t mask[2] = {1ULL << (sIdx & 7), 0ULL};
            Mul(scaleLocal[sIdx & ~7], brcbTmp, constInvScale, mask, 1, {1, 1, 0, 8, 8, 0});

            Cast(tmpInt16, xFp32, RoundMode::CAST_RINT, width);
            PipeBarrier<PIPE_V>();
            Cast(tmpHalf, tmpInt16, RoundMode::CAST_ROUND, width);
            PipeBarrier<PIPE_V>();

            LocalTensor<int8_t> outLocal = outQueue.AllocTensor<int8_t>();
            Cast(outLocal, tmpHalf, RoundMode::CAST_TRUNC, width);
            PipeBarrier<PIPE_V>();
            outQueue.EnQue(outLocal);

            outLocal = outQueue.DeQue<int8_t>();
            DataCopy(yGm[rowOff], outLocal, width);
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
    uint32_t numHeads = 0;
    uint32_t width = 0;
    float eps = 1.0e-6f;
    int32_t rowCount = 0;

    GlobalTensor<bfloat16_t> xGm, zGm, wGmB;
    GlobalTensor<float> wGmF;
    GlobalTensor<int8_t> yGm;
    GlobalTensor<float> scaleGm;

    TQue<QuePosition::VECIN, 2> inQueueX, inQueueZ;
    TQue<QuePosition::VECOUT, 2> outQueue, scaleQueue;
    TBuf<TPosition::VECCALC> xFp32Buf, zFp32Buf, tmpFp32Buf, wTiledBuf, oneBuf, scratchBuf;
};
}  // namespace

extern "C" __global__ __aicore__ void gated_rmsnorm_bf16_dynamic_quant(
    GM_ADDR x, GM_ADDR z, GM_ADDR weight, GM_ADDR y, GM_ADDR scale, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(GatedRmsnormBf16DynamicQuantTilingData);
    GET_TILING_DATA(tilingData, tiling);
    if (GetBlockIdx() >= static_cast<uint32_t>(tilingData.coreNum)) {
        return;
    }
    TPipe pipe;
    if (TILING_KEY_IS(1)) {
        GatedRmsNormBf16DynamicQuantKernel<true> op;
        op.Init(x, z, weight, y, scale, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(0)) {
        GatedRmsNormBf16DynamicQuantKernel<false> op;
        op.Init(x, z, weight, y, scale, &tilingData, &pipe);
        op.Process();
    }
}
