// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"
#include "gated_rmsnorm_bf16_dynamic_quant_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
namespace {
ge::graphStatus tileGatedRmsnormBf16DynamicQuant(gert::TilingContext* context) {
    auto* xShape = context->GetInputShape(0);
    auto* zShape = context->GetInputShape(1);
    auto* wShape = context->GetInputShape(2);
    auto* wDesc = context->GetInputDesc(2);
    auto* attrs = context->GetAttrs();
    auto* platformInfo = context->GetPlatformInfo();
    if (xShape == nullptr || zShape == nullptr || wShape == nullptr || wDesc == nullptr ||
        attrs == nullptr || platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* eps = attrs->GetAttrPointer<float>(0);
    const auto* aivLimit = attrs->GetInt(1);
    if (eps == nullptr || aivLimit == nullptr || *aivLimit <= 0) {
        return ge::GRAPH_FAILED;
    }
    const auto& xs = xShape->GetStorageShape();
    const auto& zs = zShape->GetStorageShape();
    if (xs.GetDimNum() != 3 || zs.GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    const int64_t numRows = xs.GetDim(0);
    const int64_t numHeads = xs.GetDim(1);
    const int64_t headDim = xs.GetDim(2);
    if (numRows <= 0 || numHeads <= 0 || numHeads > 64 || headDim != 128 ||
        zs.GetDim(0) != numRows || zs.GetDim(1) != numHeads || zs.GetDim(2) != 128 ||
        wShape->GetStorageShape().GetShapeSize() != 128) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t maxAiv = std::min<int64_t>(platform.GetCoreNumAiv(), *aivLimit);
    if (maxAiv <= 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t coreNum = std::min<int64_t>(numRows, maxAiv);
    const int64_t rowPerTailCore = numRows / coreNum;
    const int64_t headCoreNum = numRows % coreNum;
    const int64_t rowPerHeadCore = (headCoreNum > 0) ? (rowPerTailCore + 1) : rowPerTailCore;

    GatedRmsnormBf16DynamicQuantTilingData data;
    data.set_numRows(static_cast<int32_t>(numRows));
    data.set_numHeads(static_cast<int32_t>(numHeads));
    data.set_coreNum(static_cast<int32_t>(coreNum));
    data.set_headCoreNum(static_cast<int32_t>(headCoreNum));
    data.set_rowPerHeadCore(static_cast<int32_t>(rowPerHeadCore));
    data.set_rowPerTailCore(static_cast<int32_t>(rowPerTailCore));
    data.set_eps(*eps);

    auto* raw = context->GetRawTilingData();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetCapacity() < data.GetDataSize() || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    workspace[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(coreNum));
    const bool weightFp32 = (wDesc->GetDataType() == ge::DT_FLOAT);
    context->SetTilingKey(weightFp32 ? 1 : 0);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(GatedRmsnormBf16DynamicQuant).Tiling(tileGatedRmsnormBf16DynamicQuant);
}  // namespace optiling
