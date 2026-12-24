// SPDX-License-Identifier: Apache-2.0
#include "add_rms_norm_bf16_dynamic_quant_tiling_data.h"
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {
constexpr uint32_t kElemPerRepFp32 = 64u;
constexpr uint32_t kMaxRepeat = 255u;
constexpr float kInt8Max = 127.0f;
constexpr float kInvInt8Max = 1.0f / 127.0f;
constexpr int32_t kScaleChunk = 64;

__aicore__ inline void ReduceSumCANN(const LocalTensor<float>& dst, const LocalTensor<float>& src,
                                     const LocalTensor<float>& work, uint32_t count) {
    const uint32_t repeatTimes = count / kElemPerRepFp32;
    BinaryRepeatParams repeatParams;
    repeatParams.src0RepStride = 8;
    repeatParams.src0BlkStride = 1;
    repeatParams.src1RepStride = 0;
    repeatParams.src1BlkStride = 1;
    repeatParams.dstRepStride = 0;
    repeatParams.dstBlkStride = 1;
    Duplicate(work, 0.0f, kElemPerRepFp32);
    PipeBarrier<PIPE_V>();
    if (repeatTimes > 0) {
        Add(work, src, work, kElemPerRepFp32, static_cast<uint8_t>(repeatTimes), repeatParams);
        PipeBarrier<PIPE_V>();
    }
    WholeReduceSum(dst, work, kElemPerRepFp32, 1, 1, 1, 8);
}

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

class AddRmsNormBf16DynamicQuantKernel {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR scale, GM_ADDR xOut,
                                const AddRmsNormBf16DynamicQuantTilingData* __restrict tiling, TPipe* pipe) {
        pPipe = pipe;
        numCols = static_cast<uint32_t>(tiling->numCols);
        reloadResidualBf16 = (tiling->numRows <= 48);
        eps = tiling->eps;
        avgFactor = 1.0f / static_cast<float>(numCols);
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

        const uint64_t totalElems = static_cast<uint64_t>(rowCount) * numCols;
        x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x1) + startRow * numCols, totalElems);
        x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x2) + startRow * numCols, totalElems);
        gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma), numCols);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y) + startRow * numCols, totalElems);
        scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale) + startRow,
                                static_cast<uint64_t>(rowCount));
        xOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(xOut) + startRow * numCols, totalElems);

        pPipe->InitBuffer(inQueueX1, 2, numCols * sizeof(bfloat16_t));
        pPipe->InitBuffer(inQueueX2, 2, numCols * sizeof(bfloat16_t));
        pPipe->InitBuffer(outQueueY, 2, numCols * sizeof(int8_t));
        pPipe->InitBuffer(outQueueX, 2, numCols * sizeof(bfloat16_t));
        pPipe->InitBuffer(scaleQueue, 2, kScaleChunk * sizeof(float));
        pPipe->InitBuffer(gammaBuf, numCols * sizeof(float));
        pPipe->InitBuffer(xFp32Buf, numCols * sizeof(float));
        pPipe->InitBuffer(tmpFp32Buf, numCols * sizeof(float));
        pPipe->InitBuffer(constBuf, 256u * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (rowCount <= 0) {
            return;
        }
        LocalTensor<float> cAll = constBuf.Get<float>();
        LocalTensor<float> work64 = cAll[0];          // 64 floats for ReduceSum
        LocalTensor<float> constScale = cAll[64];     // 8
        LocalTensor<float> constInvScale = cAll[72];  // 8
        LocalTensor<float> quantScaleTmp = cAll[80];  // 8
        LocalTensor<float> one8 = cAll[88];           // 8
        LocalTensor<float> rstdBuf = cAll[96];        // 8
        LocalTensor<float> brcbTmp = cAll[128];       // 64 floats (256B) for Brcb

        Duplicate<float>(constScale, kInt8Max, 8);
        Duplicate<float>(constInvScale, kInvInt8Max, 8);
        Duplicate<float>(one8, 1.0f, 8);

        // Load gamma[numCols] BF16 once -> FP32
        LocalTensor<float> gammaFp32 = gammaBuf.Get<float>();
        LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
        LocalTensor<float> tmpFp32 = tmpFp32Buf.Get<float>();
        LocalTensor<bfloat16_t> bf16Tmp = tmpFp32.ReinterpretCast<bfloat16_t>();
        LocalTensor<int16_t> tmpInt16 = tmpFp32.ReinterpretCast<int16_t>();
        LocalTensor<half> tmpHalf = tmpFp32.ReinterpretCast<half>()[numCols];

        DataCopy(bf16Tmp, gammaGm, numCols);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Cast(gammaFp32, bf16Tmp, RoundMode::CAST_NONE, numCols);
        PipeBarrier<PIPE_V>();

        int32_t scaleBase = 0;
        LocalTensor<float> scaleLocal = scaleQueue.AllocTensor<float>();

        for (int32_t r = 0; r < rowCount; ++r) {
            const uint64_t rowOff = static_cast<uint64_t>(r) * numCols;
            LocalTensor<bfloat16_t> x1In = inQueueX1.AllocTensor<bfloat16_t>();
            LocalTensor<bfloat16_t> x2In = inQueueX2.AllocTensor<bfloat16_t>();
            DataCopy(x1In, x1Gm[rowOff], numCols);
            DataCopy(x2In, x2Gm[rowOff], numCols);
            inQueueX1.EnQue(x1In);
            inQueueX2.EnQue(x2In);

            x1In = inQueueX1.DeQue<bfloat16_t>();
            x2In = inQueueX2.DeQue<bfloat16_t>();
            Cast(xFp32, x1In, RoundMode::CAST_NONE, numCols);
            Cast(tmpFp32, x2In, RoundMode::CAST_NONE, numCols);
            PipeBarrier<PIPE_V>();
            inQueueX1.FreeTensor(x1In);
            inQueueX2.FreeTensor(x2In);

            // 1. Residual add in FP32 -> round to BF16 -> write x_out.
            // CANN npu_add_rms_norm dispatches SingleN (M <= 48) which reloads
            // BF16 x_out into FP32, vs MultiN/KernelAddRmsNorm (M > 48) which
            // keeps the exact FP32 sum for RMSNorm. Match both 0-ULP!
            Add(xFp32, xFp32, tmpFp32, numCols);
            PipeBarrier<PIPE_V>();
            LocalTensor<bfloat16_t> xOutLocal = outQueueX.AllocTensor<bfloat16_t>();
            Cast(xOutLocal, xFp32, RoundMode::CAST_RINT, numCols);
            PipeBarrier<PIPE_V>();
            if (reloadResidualBf16) {
                Cast(xFp32, xOutLocal, RoundMode::CAST_NONE, numCols);
                PipeBarrier<PIPE_V>();
            }
            outQueueX.EnQue(xOutLocal);

            // 2. Exact CANN AddRmsNorm (add_rms_norm_single_n.h ProcessBf16)
            Mul(tmpFp32, xFp32, xFp32, numCols);
            PipeBarrier<PIPE_V>();
            Muls(tmpFp32, tmpFp32, avgFactor, numCols);
            PipeBarrier<PIPE_V>();
            ReduceSumCANN(rstdBuf, tmpFp32, work64, numCols);
            PipeBarrier<PIPE_V>();
            Adds(rstdBuf, rstdBuf, eps, 1);
            PipeBarrier<PIPE_V>();
            Sqrt(rstdBuf, rstdBuf, 1);
            PipeBarrier<PIPE_V>();
            Div(rstdBuf, one8, rstdBuf, 1);
            PipeBarrier<PIPE_V>();

            event_t eventVS = static_cast<event_t>(pPipe->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eventVS);
            WaitFlag<HardEvent::V_S>(eventVS);
            float rstdValue = rstdBuf.GetValue(0);
            event_t eventSV = static_cast<event_t>(pPipe->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(eventSV);
            WaitFlag<HardEvent::S_V>(eventSV);

            Muls(xFp32, xFp32, rstdValue, numCols);
            PipeBarrier<PIPE_V>();
            // CANN intermediate BF16 round before gamma multiply
            Cast(bf16Tmp, xFp32, RoundMode::CAST_RINT, numCols);
            PipeBarrier<PIPE_V>();
            Cast(xFp32, bf16Tmp, RoundMode::CAST_NONE, numCols);
            PipeBarrier<PIPE_V>();
            Mul(xFp32, xFp32, gammaFp32, numCols);
            PipeBarrier<PIPE_V>();
            // Final BF16 round before DynamicQuant
            Cast(bf16Tmp, xFp32, RoundMode::CAST_RINT, numCols);
            PipeBarrier<PIPE_V>();
            Cast(xFp32, bf16Tmp, RoundMode::CAST_NONE, numCols);
            PipeBarrier<PIPE_V>();

            // Drain x_out to GM while computing DynamicQuant
            xOutLocal = outQueueX.DeQue<bfloat16_t>();
            DataCopy(xOutGm[rowOff], xOutLocal, numCols);
            outQueueX.FreeTensor(xOutLocal);

            // 3. Exact CANN DynamicQuant (dynamic_quant_db.h)
            Abs(tmpFp32, xFp32, numCols);
            PipeBarrier<PIPE_V>();
            ReduceMaxInplaceFp32(tmpFp32, numCols);
            PipeBarrier<PIPE_V>();
            Brcb(brcbTmp, tmpFp32, 1, {1, 8});
            PipeBarrier<PIPE_V>();
            Div(quantScaleTmp, constScale, brcbTmp, 8);
            PipeBarrier<PIPE_V>();
            Mul(xFp32, xFp32, quantScaleTmp, kElemPerRepFp32, static_cast<uint8_t>(numCols >> 6), {1, 1, 0, 8, 8, 0});
            PipeBarrier<PIPE_V>();

            const int32_t sIdx = r - scaleBase;
            uint64_t mask[2] = {1ULL << (sIdx & 7), 0ULL};
            Mul(scaleLocal[sIdx & ~7], brcbTmp, constInvScale, mask, 1, {1, 1, 0, 8, 8, 0});

            Cast(tmpInt16, xFp32, RoundMode::CAST_RINT, numCols);
            PipeBarrier<PIPE_V>();
            Cast(tmpHalf, tmpInt16, RoundMode::CAST_ROUND, numCols);
            PipeBarrier<PIPE_V>();

            LocalTensor<int8_t> yOutLocal = outQueueY.AllocTensor<int8_t>();
            Cast(yOutLocal, tmpHalf, RoundMode::CAST_TRUNC, numCols);
            PipeBarrier<PIPE_V>();
            outQueueY.EnQue(yOutLocal);

            yOutLocal = outQueueY.DeQue<int8_t>();
            DataCopy(yGm[rowOff], yOutLocal, numCols);
            outQueueY.FreeTensor(yOutLocal);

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
    uint32_t numCols = 0;
    bool reloadResidualBf16 = false;
    float eps = 1.0e-6f;
    float avgFactor = 0.0f;
    int32_t rowCount = 0;

    GlobalTensor<bfloat16_t> x1Gm, x2Gm, gammaGm, xOutGm;
    GlobalTensor<int8_t> yGm;
    GlobalTensor<float> scaleGm;

    TQue<QuePosition::VECIN, 2> inQueueX1, inQueueX2;
    TQue<QuePosition::VECOUT, 2> outQueueY, outQueueX, scaleQueue;
    TBuf<TPosition::VECCALC> gammaBuf, xFp32Buf, tmpFp32Buf, constBuf;
};
}  // namespace

extern "C" __global__ __aicore__ void add_rms_norm_bf16_dynamic_quant(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR scale, GM_ADDR xOut,
    GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AddRmsNormBf16DynamicQuantTilingData);
    GET_TILING_DATA(tilingData, tiling);
    if (GetBlockIdx() >= static_cast<uint32_t>(tilingData.coreNum)) {
        return;
    }
    TPipe pipe;
    AddRmsNormBf16DynamicQuantKernel op;
    op.Init(x1, x2, gamma, y, scale, xOut, &tilingData, &pipe);
    op.Process();
}
