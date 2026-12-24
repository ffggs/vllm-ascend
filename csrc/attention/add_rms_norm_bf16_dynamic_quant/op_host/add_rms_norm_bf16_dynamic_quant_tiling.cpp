// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"
#include "add_rms_norm_bf16_dynamic_quant_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
namespace {
ge::graphStatus tileAddRmsNormBf16DynamicQuant(gert::TilingContext* context) {
    auto* x1Shape = context->GetInputShape(0);
    auto* x2Shape = context->GetInputShape(1);
    auto* gShape = context->GetInputShape(2);
    auto* attrs = context->GetAttrs();
    auto* platformInfo = context->GetPlatformInfo();
    if (x1Shape == nullptr || x2Shape == nullptr || gShape == nullptr ||
        attrs == nullptr || platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* eps = attrs->GetAttrPointer<float>(0);
    const auto* aivLimit = attrs->GetInt(1);
    if (eps == nullptr || aivLimit == nullptr || *aivLimit <= 0) {
        return ge::GRAPH_FAILED;
    }
    const auto& s1 = x1Shape->GetStorageShape();
    const auto& s2 = x2Shape->GetStorageShape();
    if (s1.GetDimNum() != 2 || s2.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t numRows = s1.GetDim(0);
    const int64_t numCols = s1.GetDim(1);
    if (numRows <= 0 || numCols <= 0 || (numCols % 64) != 0 || numCols > 8192 ||
        s2.GetDim(0) != numRows || s2.GetDim(1) != numCols ||
        gShape->GetStorageShape().GetShapeSize() != numCols) {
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

    AddRmsNormBf16DynamicQuantTilingData data;
    data.set_numRows(static_cast<int32_t>(numRows));
    data.set_numCols(static_cast<int32_t>(numCols));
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
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(AddRmsNormBf16DynamicQuant).Tiling(tileAddRmsNormBf16DynamicQuant);
}  // namespace optiling
